# Copied unchanged from rcortez056-spec/agent-action-ledger, actionledger/verify.py, at commit 04e2084.
"""Check a ledger file from the first line to the last."""

from __future__ import annotations

import json
from dataclasses import dataclass

from . import chain


@dataclass(frozen=True)
class Problem:
    line: int  # 1-based line in the file; 0 when the problem is about the file as a whole
    kind: str
    message: str


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    entries: int  # entries that checked out before the first problem
    head: str  # hash of the last good entry (GENESIS for none)
    problem: Problem | None = None

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "entries": self.entries,
            "head": self.head,
            "problem": None if self.problem is None else {
                "line": self.problem.line, "kind": self.problem.kind, "message": self.problem.message},
        }


def read_entries(path):
    """Yield (line_number, text) for each line of the file. Raises OSError if unreadable."""
    with open(path, "rb") as handle:
        for number, raw in enumerate(handle, 1):
            yield number, raw


def verify_file(path, key: bytes | None = None, expect_head: str | None = None,
                expect_count: int | None = None) -> VerifyResult:
    """Walk the whole file. Stops at the first problem.

    `expect_head` and `expect_count` are values you saved earlier (from `head`). They are the
    only way to notice entries cut off the end of the file.
    """
    count, prev = 0, chain.GENESIS
    for number, raw in read_entries(path):
        problem = _check_line(number, raw, count, prev, key)
        if isinstance(problem, Problem):
            return VerifyResult(False, count, prev, problem)
        count, prev = problem  # (seq, hash) of the good entry
    if expect_count is not None and count != expect_count:
        return VerifyResult(False, count, prev, Problem(
            0, "count_mismatch", f"expected {expect_count} entries, found {count}"
            + (" (entries may have been cut off the end)" if count < expect_count else "")))
    if expect_head is not None and prev != expect_head:
        return VerifyResult(False, count, prev, Problem(
            0, "head_mismatch", "the last entry is not the one you saved earlier"))
    return VerifyResult(True, count, prev)


def _check_line(number, raw, count, prev, key):
    if not raw.endswith(b"\n"):
        return Problem(number, "partial_line", "the last line is cut off (no line ending)")
    text = raw.rstrip(b"\n")
    if not text.strip():
        return Problem(number, "blank_line", "blank line in the ledger")
    try:
        entry = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, UnicodeDecodeError) as exc:
        return Problem(number, "bad_json", f"not valid JSON ({exc})")
    if not isinstance(entry, dict) or set(entry) != set(chain.FIELDS):
        return Problem(number, "bad_shape", f"an entry needs exactly these fields: {', '.join(chain.FIELDS)}")
    if (isinstance(entry["seq"], bool) or not isinstance(entry["seq"], int)
            or not isinstance(entry["ts"], str)
            or not isinstance(entry["agent"], str) or not entry["agent"]
            or not isinstance(entry["action"], str) or not entry["action"]
            or not isinstance(entry["data"], dict)
            or not chain.is_hash(entry["prev"]) or not chain.is_hash(entry["hash"])):
        return Problem(number, "bad_shape", "a field has the wrong type")
    if entry["seq"] != count + 1:
        return Problem(number, "bad_seq", f"expected entry {count + 1}, found {entry['seq']} (an entry was removed, added or moved)")
    if entry["prev"] != prev:
        return Problem(number, "bad_prev", "does not point at the entry before it (an entry was removed, added or moved)")
    if chain.digest(entry, key) != entry["hash"]:
        return Problem(number, "bad_hash", "the entry was changed after it was written"
                       + ("" if key else " (or it was written with a secret key and none was given)"))
    return entry["seq"], entry["hash"]


def _reject_constant(name):
    raise ValueError(f"{name} is not allowed")
