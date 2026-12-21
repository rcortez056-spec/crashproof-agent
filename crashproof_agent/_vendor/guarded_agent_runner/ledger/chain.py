# Copied unchanged from rcortez056-spec/agent-action-ledger, actionledger/chain.py, at commit 04e2084.
"""How an entry is turned into bytes and hashed. Everything else builds on this."""

from __future__ import annotations

import hashlib
import hmac
import json

GENESIS = "0" * 64
FIELDS = ("seq", "ts", "agent", "action", "data", "prev", "hash")


def canonical(entry: dict) -> bytes:
    """The bytes that get hashed: every field except `hash`, sorted keys, no spaces."""
    body = {k: v for k, v in entry.items() if k != "hash"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(entry: dict, key: bytes | None = None) -> str:
    """SHA-256 of the entry, or HMAC-SHA-256 when a secret key is given."""
    data = canonical(entry)
    if key:
        return hmac.new(key, data, hashlib.sha256).hexdigest()
    return hashlib.sha256(data).hexdigest()


def line(entry: dict) -> str:
    """One entry as the line written to the file (without the newline)."""
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def is_hash(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
