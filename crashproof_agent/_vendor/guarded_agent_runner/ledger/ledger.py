# Copied unchanged from rcortez056-spec/agent-action-ledger, actionledger/ledger.py, at commit 04e2084.
"""Ledger: an append-only file where each entry carries the hash of the one before it."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from . import chain


class LedgerError(Exception):
    """The ledger file cannot be appended to safely, or the entry is not valid."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class Ledger:
    """Append actions to a ledger file.

    One entry per line of JSON. `append` writes the new line and flushes it to disk before
    returning. It does not re-check the whole chain; use `verify` for that.
    """

    def __init__(self, path, key: bytes | None = None, clock=_utc_now):
        self.path = Path(path)
        self.key = key
        self._clock = clock
        self._seq = 0
        self._prev = chain.GENESIS
        self._size = None  # file size our cached head corresponds to

    def append(self, agent: str, action: str, data: dict | None = None) -> dict:
        if not isinstance(agent, str) or not agent.strip():
            raise LedgerError("agent must be non-empty text")
        if not isinstance(action, str) or not action.strip():
            raise LedgerError("action must be non-empty text")
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise LedgerError("data must be a dict")
        self._sync()
        entry = {
            "seq": self._seq + 1,
            "ts": self._clock(),
            "agent": agent,
            "action": action,
            "data": data,
            "prev": self._prev,
        }
        try:
            entry["hash"] = chain.digest(entry, self.key)
            text = chain.line(entry)
        except (TypeError, ValueError) as exc:
            raise LedgerError(f"data cannot be written as JSON: {exc}") from exc
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, (text + "\n").encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        self._seq, self._prev = entry["seq"], entry["hash"]
        self._size = os.path.getsize(self.path)
        return entry

    def head(self) -> tuple[int, str]:
        """(count, hash) of the last entry: (0, GENESIS) for an empty ledger."""
        self._sync()
        return self._seq, self._prev

    # ---- internals ----------------------------------------------------------

    def _sync(self) -> None:
        """Load the last entry from disk if the file is not what we last saw."""
        size = os.path.getsize(self.path) if self.path.exists() else 0
        if self._size == size:
            return
        self._seq, self._prev = 0, chain.GENESIS
        if size:
            raw = self.path.read_bytes()
            if not raw.endswith(b"\n"):
                raise LedgerError(f"{self.path.name} ends in a partial line; repair or move it before appending")
            last = raw.rstrip(b"\n").rsplit(b"\n", 1)[-1]
            try:
                entry = json.loads(last)
                seq, prev = entry["seq"], entry["hash"]
            except (ValueError, KeyError, TypeError) as exc:
                raise LedgerError(f"the last line of {self.path.name} is not a ledger entry") from exc
            if isinstance(seq, bool) or not isinstance(seq, int) or not chain.is_hash(prev):
                raise LedgerError(f"the last line of {self.path.name} is not a ledger entry")
            self._seq, self._prev = seq, prev
        self._size = size
