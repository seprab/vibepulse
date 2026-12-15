import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.tokenserver import claude_accounts, statusline_bridge as bridge
from tools.tokenserver import tokenserver


NOW = 1_800_000_000
SESSION_RESET = NOW + 4 * 3600
WEEK_RESET = NOW + 5 * 86400
# An absolute directory on every platform (Windows needs a drive).
BASE = Path(tempfile.gettempdir()).resolve()


def spec(account_id, label, name):
    return f"{account_id}:{label}:{BASE / name}"


def raw_payload(config_dir, five=None, week=None):
    limits = {}
    if five is not None:
        limits["five_hour"] = {"used_percentage": five[0],
                               "resets_at": five[1]}
    if week is not None:
        limits["seven_day"] = {"used_percentage": week[0],
                               "resets_at": week[1]}
    return json.dumps({
        "version": "2.1.0",
        "transcript_path": str(Path(config_dir) / "projects" / "r" / "s.jsonl"),
        "rate_limits": limits,
    }).encode("utf-8")


class ParseAccountSpecTests(unittest.TestCase):
    def test_parses_id_label_and_path(self):
        account = claude_accounts.parse_account_spec(
            spec("org", "ORG", ".claude"))
        self.assertEqual(account.id, "org")
        self.assertEqual(account.label, "ORG")
        self.assertEqual(account.config_dir, BASE / ".claude")
        self.assertEqual(account.projects_dir, BASE / ".claude" / "projects")
        self.assertEqual(account.sample_key,
                         bridge.dir_account_key(BASE / ".claude"))

    def test_path_may_contain_a_colon_and_a_tilde(self):
        self.assertEqual(
            claude_accounts.parse_account_spec(spec("p", "P", "a:b")).config_dir,
            BASE / "a:b")
        self.assertTrue(claude_accounts.parse_account_spec(
            "p:P:~/.claude-personal").config_dir.is_absolute())

    def test_rejects_malformed_specs(self):
        for value in ("org", "org:ORG", "Org:ORG:/x", "org::/x",
                      "org:ORG:", "org:ORG:relative/dir",
                      "-org:ORG:/x", "org:" + "L" * 17 + ":/x",
                      "org:ORG:/x\n", "org: ORG:/x"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                claude_accounts.parse_account_spec(value)

    def test_rejects_repeated_ids_and_directories(self):
        parse = claude_accounts.parse_account_spec
        with self.assertRaises(ValueError):
            claude_accounts.validate_accounts(
                [parse(spec("a", "A", "x")), parse(spec("a", "B", "y"))])
        with self.assertRaises(ValueError):
            claude_accounts.validate_accounts(
                [parse(spec("a", "A", "x")),
                 parse(spec("b", "B", "x") + "/")])
        with self.assertRaises(ValueError):
            claude_accounts.validate_accounts(
                [parse(spec(f"a{n}", "A", f"x{n}")) for n in range(5)])

    def test_tokenserver_flag_uses_the_same_parser(self):
        args = tokenserver._build_arg_parser().parse_args(
            ["--claude-account", spec("org", "ORG", "o"),
             "--claude-account", spec("personal", "PERSONAL", "p")])
        self.assertEqual([a.id for a in args.claude_account],
                         ["org", "personal"])
        self.assertEqual(
            tokenserver._build_arg_parser().parse_args([]).claude_account,
            [])
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            tokenserver._build_arg_parser().parse_args(
                ["--claude-account", "bad"])


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.state = root / "state"
        self.org_dir = root / "org"
        self.personal_dir = root / "personal"
        self.accounts = [
            claude_accounts.ClaudeAccount("org", "ORG", self.org_dir),
            claude_accounts.ClaudeAccount("personal", "PERSONAL",
                                          self.personal_dir),
        ]
        self.jobs = {"org": {"active_count": 0, "jobs": []},
                     "personal": {"active_count": 0, "jobs": []}}
        self.service = claude_accounts.ClaudeAccountsService(
            self.accounts, sample_path=self.state / bridge.SAMPLE_NAME,
            state_dir=self.state,
            agent_sources={key: (lambda key=key: self.jobs[key])
                           for key in self.jobs})

    def record(self, config_dir, at, five=None, week=None):
        bridge.record_sample(raw_payload(config_dir, five, week), now=at,
                             directory=self.state, config_dir=config_dir,
                             scoped=True)

    def test_no_sample_is_all_null_in_declared_order(self):
        self.service.refresh(now=NOW)
        payload = self.service.snapshot(now=NOW)
        self.assertEqual(payload["v"], 1)
        self.assertEqual([a["id"] for a in payload["accounts"]],
                         ["org", "personal"])
        self.assertEqual([a["label"] for a in payload["accounts"]],
                         ["ORG", "PERSONAL"])
        for account in payload["accounts"]:
            self.assertEqual(account["session"], {
                "pct": None, "resetMin": None, "stale": False,
                "hourDeltaPct": None})
            self.assertEqual(account["week"], {
                "pct": None, "resetMin": None, "stale": False,
                "todayDeltaPct": None})
            self.assertIsNone(account["observedAgeS"])
            self.assertEqual(account["agents"],
                             {"active_count": 0, "jobs": []})
        json.dumps(payload)  # the wire form serializes

    def test_snapshot_before_the_first_refresh_is_null_not_an_error(self):
        payload = self.service.snapshot(now=NOW)
        self.assertIsNone(payload["accounts"][0]["session"]["pct"])

    def test_each_account_reads_only_its_own_entry(self):
        self.record(self.personal_dir, NOW, five=(30.0, SESSION_RESET),
                    week=(12.5, WEEK_RESET))
        # A legacy single-account reading must never be borrowed.
        bridge.record_sample(raw_payload(self.org_dir, (99.0, SESSION_RESET)),
                             now=NOW, directory=self.state)
        self.service.refresh(now=NOW + 60)
        org, personal = self.service.snapshot(now=NOW + 60)["accounts"]
        self.assertIsNone(org["session"]["pct"])
        self.assertIsNone(org["observedAgeS"])
        self.assertEqual(personal["session"]["pct"], 30.0)
        self.assertEqual(personal["session"]["resetMin"], 239)
        self.assertFalse(personal["session"]["stale"])
        self.assertEqual(personal["week"]["pct"], 12.5)
        self.assertEqual(personal["week"]["resetMin"], 5 * 24 * 60 - 1)
        self.assertEqual(personal["observedAgeS"], 60)
        # One fresh sample in a window that began before the hour: no
        # baseline yet, so no delta is invented.
        self.assertIsNone(personal["session"]["hourDeltaPct"])

    def test_old_observation_is_stale_but_still_shown(self):
        self.record(self.org_dir, NOW, week=(40.0, WEEK_RESET))
        later = NOW + bridge.FRESH_S + 1
        self.service.refresh(now=later)
        org = self.service.snapshot(now=later)["accounts"][0]
        self.assertEqual(org["week"]["pct"], 40.0)
        self.assertTrue(org["week"]["stale"])
        self.assertEqual(org["observedAgeS"], bridge.FRESH_S + 1)
        self.assertIsNone(org["session"]["pct"])

    def test_reset_window_disappears_between_refreshes(self):
        self.record(self.org_dir, NOW, five=(50.0, NOW + 600))
        self.service.refresh(now=NOW)
        org = self.service.snapshot(now=NOW + 601)["accounts"][0]
        self.assertIsNone(org["session"]["pct"])
        self.assertIsNone(org["session"]["resetMin"])
        self.assertIsNone(org["observedAgeS"])

    def test_deltas_come_from_the_accounts_own_history(self):
        self.record(self.org_dir, NOW, five=(10.0, SESSION_RESET),
                    week=(20.0, WEEK_RESET))
        self.service.refresh(now=NOW)
        later = NOW + 20 * 60
        self.record(self.org_dir, later, five=(16.0, SESSION_RESET),
                    week=(23.0, WEEK_RESET))
        self.service.refresh(now=later)
        org, personal = self.service.snapshot(now=later)["accounts"]
        self.assertEqual(org["session"]["hourDeltaPct"], 6.0)
        self.assertEqual(org["week"]["todayDeltaPct"], 3.0)
        self.assertIsNone(personal["session"]["hourDeltaPct"])
        history = claude_accounts.history_path(self.state, self.accounts[0])
        self.assertTrue(history.is_file())
        self.assertFalse(claude_accounts.history_path(
            self.state, self.accounts[1]).exists())

    def test_stale_windows_are_not_recorded_as_measurements(self):
        self.record(self.org_dir, NOW, week=(20.0, WEEK_RESET))
        self.service.refresh(now=NOW + bridge.FRESH_S + 1)
        self.assertFalse(claude_accounts.history_path(
            self.state, self.accounts[0]).exists())

    def test_agents_are_per_account_bounded_and_contract_shaped(self):
        job = {"task_id": "t", "event_id": "e", "state": "working",
               "project": "vibepulse", "activity": "editing",
               "model": "OPUS 5", "effort": "high", "updated_ms": 1200}
        self.jobs["personal"] = {
            "active_count": 6,
            "jobs": [dict(job, task_id=f"t{n}") for n in range(6)]}
        self.service.refresh(now=NOW)
        org, personal = self.service.snapshot(now=NOW)["accounts"]
        self.assertEqual(org["agents"], {"active_count": 0, "jobs": []})
        self.assertEqual(personal["agents"]["active_count"], 6)
        self.assertEqual(len(personal["agents"]["jobs"]), 4)
        self.assertEqual(personal["agents"]["jobs"][0], {
            "state": "working", "project": "vibepulse",
            "activity": "editing", "model": "OPUS 5", "effort": "high",
            "updated_ms": 1200})

    def test_a_failing_agent_source_empties_only_that_account(self):
        def boom():
            raise RuntimeError("x")
        self.service._agent_sources["org"] = boom
        self.jobs["personal"] = {"active_count": 1, "jobs": [
            {"state": "waiting", "project": None, "activity": None,
             "model": None, "effort": None, "updated_ms": 5}]}
        with self.assertLogs("tokenserver.accounts", level="WARNING"):
            org, personal = self.service.snapshot(now=NOW)["accounts"]
        self.assertEqual(org["agents"], {"active_count": 0, "jobs": []})
        self.assertEqual(personal["agents"]["active_count"], 1)

    def test_snapshot_does_no_file_io(self):
        self.record(self.org_dir, NOW, five=(10.0, SESSION_RESET))
        self.service.refresh(now=NOW)
        with mock.patch.object(bridge, "peek_sample",
                               side_effect=AssertionError("I/O")):
            self.assertEqual(
                self.service.snapshot(now=NOW)["accounts"][0]["session"]
                ["pct"], 10.0)


class AgentWatcherTests(unittest.TestCase):
    def test_claude_only_watcher_has_no_codex_source(self):
        from tools.tokenserver.agent_status import AgentStatusService
        with tempfile.TemporaryDirectory() as tmp:
            service = AgentStatusService(projects_dir=tmp,
                                         codex_sessions=None)
            self.assertEqual([s[0] for s in service._sources()], ["claude"])
            service.poll_once()
            self.assertEqual(service.snapshot()["agents"]["claude"],
                             {"active_count": 0, "jobs": []})


class HandlerRouteTests(unittest.TestCase):
    def _handler(self, path):
        handler = tokenserver.Handler.__new__(tokenserver.Handler)
        handler.path = path
        handler.client_address = ("127.0.0.1", 4711)
        handler._send = mock.Mock()
        handler._record_panel_poll = mock.Mock()
        return handler

    def test_route_without_declared_accounts_is_an_empty_list(self):
        handler = self._handler("/api/claude-accounts")
        with mock.patch.object(tokenserver.Handler, "claude_accounts", None):
            handler.do_GET()
        handler._send.assert_called_once_with(200, {"v": 1, "accounts": []})
        handler._record_panel_poll.assert_called_once()

    def test_route_serves_the_service_snapshot(self):
        handler = self._handler("/api/claude-accounts")
        service = mock.Mock()
        service.snapshot.return_value = {"v": 1, "accounts": [{"id": "org"}]}
        with mock.patch.object(tokenserver.Handler, "claude_accounts",
                               service):
            handler.do_GET()
        handler._send.assert_called_once_with(
            200, {"v": 1, "accounts": [{"id": "org"}]})

    def test_declared_accounts_retarget_the_tokens_statusline_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            accounts = [
                claude_accounts.ClaudeAccount("org", "ORG", root / "org"),
                claude_accounts.ClaudeAccount("p", "P", root / "p")]
            status = mock.Mock()
            status.snapshot.return_value = {
                "agents": {"claude": {"active_count": 0, "jobs": []}}}
            with mock.patch.object(tokenserver, "_claude_statusline_account_key",
                                   bridge.ACCOUNT_KEY), \
                    mock.patch.object(tokenserver,
                                      "_claude_statusline_account_label",
                                      "assumed-single"), \
                    mock.patch.object(tokenserver.Handler, "claude_accounts",
                                      None), \
                    mock.patch.object(tokenserver.Handler, "projects_dir",
                                      root / "org" / "projects"), \
                    mock.patch.object(tokenserver, "_state_dir",
                                      return_value=root / "state"), \
                    mock.patch.object(tokenserver, "AgentStatusService") as ctor:
                started = tokenserver._start_claude_accounts(accounts, status)
                try:
                    self.assertEqual(
                        tokenserver._claude_statusline_account_key,
                        accounts[0].sample_key)
                    self.assertEqual(
                        tokenserver._claude_statusline_account_label,
                        "declared:org")
                    # The main watcher already tails org's projects; only
                    # the second account gets its own Claude-only watcher.
                    ctor.assert_called_once_with(
                        projects_dir=accounts[1].projects_dir,
                        codex_sessions=None)
                    view = tokenserver.Handler.claude_accounts
                    self.assertEqual(
                        [a["id"] for a in view.snapshot()["accounts"]],
                        ["org", "p"])
                finally:
                    for service in started:
                        service.stop()
                    tokenserver.Handler.claude_accounts = None


if __name__ == "__main__":
    unittest.main()
