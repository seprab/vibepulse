"""Operator-declared Claude accounts: per-account quota and agent activity.

A computer with two Claude accounts keeps them in two Claude Code config
directories (``CLAUDE_CONFIG_DIR``).  The operator declares each one on the
service command line::

    --claude-account org:ORG:~/.claude
    --claude-account personal:PERSONAL:~/.claude-personal

and ``GET /api/claude-accounts`` serves, per account and in that order:

* the session (5 h) and week windows from the statusLine bridge's sample
  entry for that config directory (``dir:<config_dir_key>``, see
  ``statusline_bridge.py``), with reset minutes, a per-window stale flag,
  the hour/today deltas from a per-account usage history, and the age of
  the newest observation;
* the agent jobs read from that directory's ``projects/`` transcripts, in
  ``agent_status.AgentStatusStore.snapshot()``'s order and bound.

The binding is the config directory and nothing else: the bridge books a
reading under a directory only when the payload's transcript lives there,
and the tokenserver never guesses which account a reading belongs to.
Missing data is ``null`` -- never zero, never borrowed from another account.

The HTTP handler only copies: quota state is refreshed by one background
thread (file read, history write), and the agent snapshot is the store's
own cheap locked copy, so the route is safe to poll every few seconds.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

if __package__:
    from . import statusline_bridge
    from .agent_status import PUBLIC_JOB_LIMIT
    from .usage_history import UsageHistory
else:  # run directly from tools/tokenserver
    import statusline_bridge
    from agent_status import PUBLIC_JOB_LIMIT
    from usage_history import UsageHistory

log = logging.getLogger("tokenserver.accounts")

PAYLOAD_VERSION = 1
MAX_ACCOUNTS = 4
LABEL_MAX_CHARS = 16
REFRESH_S = 5.0
HISTORY_PREFIX = "claude-account-"
HISTORY_SUFFIX = "-usage-history.json"
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,15}$")
_WINDOWS = (("five_hour", "session"), ("seven_day", "week"))


@dataclass(frozen=True)
class ClaudeAccount:
    id: str
    label: str
    config_dir: Path

    @property
    def sample_key(self) -> str:
        return statusline_bridge.dir_account_key(self.config_dir)

    @property
    def projects_dir(self) -> Path:
        return self.config_dir / "projects"


def parse_account_spec(value: str) -> ClaudeAccount:
    """``id:LABEL:/path/to/config_dir`` -> :class:`ClaudeAccount`.

    The id is a short lowercase slug (it names a state file), the label is
    what the panel shows, the path may contain ``:`` and ``~``.
    """
    if not isinstance(value, str) or "\n" in value or "\x00" in value:
        raise ValueError("expected id:LABEL:/path/to/claude/config/dir")
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise ValueError("expected id:LABEL:/path/to/claude/config/dir")
    account_id, label, path = parts
    if not _ID.match(account_id):
        raise ValueError("account id must be 1-16 of a-z, 0-9, '_' or '-', "
                         "starting with a letter or digit")
    if (not label or len(label) > LABEL_MAX_CHARS or not label.isprintable()
            or label != label.strip()):
        raise ValueError(f"account label must be 1-{LABEL_MAX_CHARS} "
                         "printable characters")
    if not path.strip():
        raise ValueError("account config directory is empty")
    config_dir = Path(path).expanduser()
    if not config_dir.is_absolute():
        raise ValueError("account config directory must be an absolute path")
    return ClaudeAccount(account_id, label, config_dir)


def validate_accounts(accounts) -> List[ClaudeAccount]:
    accounts = list(accounts or ())
    if len(accounts) > MAX_ACCOUNTS:
        raise ValueError(f"at most {MAX_ACCOUNTS} Claude accounts")
    ids = set()
    keys = set()
    for account in accounts:
        if account.id in ids:
            raise ValueError(f"Claude account id {account.id!r} repeated")
        if account.sample_key in keys:
            raise ValueError(f"Claude account {account.id!r} repeats another "
                             "account's config directory")
        ids.add(account.id)
        keys.add(account.sample_key)
    return accounts


def history_path(state_dir: Path, account: ClaudeAccount) -> Path:
    return Path(state_dir) / f"{HISTORY_PREFIX}{account.id}{HISTORY_SUFFIX}"


def _empty_agents() -> dict:
    return {"active_count": 0, "jobs": []}


def _public_agents(value) -> dict:
    """The contract's agent block from one provider's snapshot entry."""
    if not isinstance(value, dict):
        return _empty_agents()
    jobs = []
    for job in list(value.get("jobs") or ())[:PUBLIC_JOB_LIMIT]:
        if not isinstance(job, dict):
            continue
        state = job.get("state")
        if state not in ("working", "waiting", "error", "done"):
            continue
        jobs.append({
            "state": state,
            "project": job.get("project"),
            "activity": job.get("activity"),
            "model": job.get("model"),
            "effort": job.get("effort"),
            "updated_ms": int(job.get("updated_ms") or 0),
        })
    active = value.get("active_count")
    if not isinstance(active, int) or isinstance(active, bool) or active < 0:
        active = sum(job["state"] in ("working", "waiting", "error")
                     for job in jobs)
    return {"active_count": active, "jobs": jobs}


class ClaudeAccountsService:
    """Cached per-account quota view plus live per-account agent status."""

    def __init__(self, accounts, *, sample_path: Path, state_dir: Path,
                 agent_sources: Optional[Dict[str, Callable[[], dict]]] = None,
                 now: Callable[[], float] = time.time,
                 refresh_s: float = REFRESH_S,
                 history_factory=UsageHistory):
        self.accounts = validate_accounts(accounts)
        self.sample_path = Path(sample_path)
        self._agent_sources = dict(agent_sources or {})
        self._now = now
        self._refresh_s = refresh_s
        self._histories = {
            account.id: history_factory(history_path(state_dir, account))
            for account in self.accounts}
        self._lock = threading.Lock()
        # account id -> {"windows": {...}, "deltas": {...}}; None until the
        # first refresh.
        self._quota = {account.id: None for account in self.accounts}
        self._sample_status = "not_checked"
        self._stop = threading.Event()
        self._thread = None

    # --- quota (background) ------------------------------------------------

    def refresh(self, now: Optional[float] = None) -> None:
        """Read the bridge sample once and rebuild every account's view."""
        current = self._now() if now is None else now
        status, document = statusline_bridge.peek_sample(self.sample_path)
        views = {}
        for account in self.accounts:
            summary = (statusline_bridge.summarize_sample(
                document, int(current), account.sample_key)
                if status == "ok" else None)
            windows = summary["windows"] if summary else {}
            history = self._histories[account.id]
            samples = []
            kept = {}
            for source, name in _WINDOWS:
                window = windows.get(source)
                if window is None:
                    continue
                kept[name] = {"pct": float(window["pct"]),
                              "resets_at": int(window["resets_at"]),
                              "seen": int(window["seen"])}
                if window["fresh"]:
                    samples.append(("claude", name, float(window["pct"]),
                                    int(window["resets_at"])))
            try:
                if samples:
                    history.record_many(samples, at=current)
            except Exception as error:  # history is a nicety, not the reading
                log.warning("claude-accounts: %s history not saved (%s)",
                            account.id, type(error).__name__)
            day_start = datetime.fromtimestamp(current).astimezone().replace(
                hour=0, minute=0, second=0, microsecond=0).timestamp()
            deltas = {"session": None, "week": None}
            if "session" in kept:
                deltas["session"] = history.delta_since(
                    "claude", "session", current - 3600,
                    kept["session"]["resets_at"], now=current)
            if "week" in kept:
                deltas["week"] = history.delta_since(
                    "claude", "week", day_start,
                    kept["week"]["resets_at"], now=current)
            views[account.id] = {"windows": kept, "deltas": deltas}
        with self._lock:
            self._quota = views
            changed = status != self._sample_status
            self._sample_status = status
        if changed:
            log.info("claude-accounts: bridge sample %s", status)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.refresh()
            except Exception as error:
                log.warning("claude-accounts refresh failed (%s)",
                            type(error).__name__)
            if self._stop.wait(self._refresh_s):
                break

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="claude-accounts", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)

    # --- the response (request threads; copies only) ---------------------

    @staticmethod
    def _window(window, delta, delta_key: str, now: float) -> dict:
        if window is None or window["resets_at"] <= now:
            return {"pct": None, "resetMin": None, "stale": False,
                    delta_key: None}
        age = max(0, int(now) - window["seen"])
        return {
            "pct": round(window["pct"], 1),
            "resetMin": max(0, int(round((window["resets_at"] - now) / 60))),
            "stale": age > statusline_bridge.FRESH_S,
            delta_key: (None if delta is None or not math.isfinite(delta)
                        else round(float(delta), 1)),
        }

    def _agents(self, account: ClaudeAccount) -> dict:
        source = self._agent_sources.get(account.id)
        if source is None:
            return _empty_agents()
        try:
            return _public_agents(source())
        except Exception as error:
            log.warning("claude-accounts: %s agent snapshot failed (%s)",
                        account.id, type(error).__name__)
            return _empty_agents()

    def snapshot(self, now: Optional[float] = None) -> dict:
        current = self._now() if now is None else now
        with self._lock:
            quota = dict(self._quota)
        accounts = []
        for account in self.accounts:
            view = quota.get(account.id) or {"windows": {}, "deltas": {}}
            windows = view["windows"]
            deltas = view["deltas"]
            session = self._window(windows.get("session"),
                                   deltas.get("session"), "hourDeltaPct",
                                   current)
            week = self._window(windows.get("week"), deltas.get("week"),
                                "todayDeltaPct", current)
            seen = [window["seen"] for window in windows.values()
                    if window["resets_at"] > current]
            accounts.append({
                "id": account.id,
                "label": account.label,
                "session": session,
                "week": week,
                "observedAgeS": (max(0, int(current) - max(seen))
                                 if seen else None),
                "agents": self._agents(account),
            })
        return {"v": PAYLOAD_VERSION, "accounts": accounts}

    def summary(self) -> dict:
        """Content-free health for ``GET /``."""
        with self._lock:
            status = self._sample_status
        return {"accounts": [account.id for account in self.accounts],
                "sample": status}
