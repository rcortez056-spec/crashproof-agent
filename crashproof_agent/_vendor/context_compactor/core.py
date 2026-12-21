"""Shrink a chat history to fit a token budget. Standard library only.

Steps run in order and stop as soon as the history fits:

1. dedupe     drop earlier copies of a message that repeats later
2. truncate   cut the middle out of very long tool outputs
3. summarize  replace the remaining old messages with one summary made of
              their highest-scoring sentences (extractive, no model involved)

Never touched: system messages, the last N messages, messages marked
"pinned": true, and messages that match a --pin pattern.

Keep this file and docs/compactor.js in step. The test suite runs both on
the same random chats and fails if their output differs.
"""
from __future__ import annotations

import re

OVERHEAD = 4  # per-message allowance for role and formatting
SUMMARY_BULLETS_PER_MESSAGE = 3
BULLET_MAX_CHARS = 200
MIN_BULLET_SCORE = 3  # weaker sentences are not worth a line in the summary
TOOL_PENALTY = 3  # tool output is mostly structure, so its lines rank lower

CUES = frozenset(
    "must never always decided decision agreed prefer prefers deadline because "
    "required limit budget only cannot can't dont don't important remember "
    "note todo".split()
)

_WS = re.compile(r"[ \t\r\n]+")
_SPLIT = re.compile(r"(?<=[.!?])[ \t\r\n]+|[\r\n]+")
_CAP = re.compile(r"^[A-Z][A-Za-z0-9_-]*$")
_STRIP = ".,;:!?()[]{}\"'"
_WS_CHARS = " \t\r\n"


class CompactError(ValueError):
    """Bad input: not a list of {role, content} messages, bad budget or pattern."""


def estimate_tokens(text: str) -> int:
    """Rough token count: one token per four characters, rounded up."""
    return -(-len(text) // 4)


def message_tokens(message: dict) -> int:
    return estimate_tokens(message["content"]) + OVERHEAD


def total_tokens(messages) -> int:
    return sum(message_tokens(m) for m in messages)


def _normalize(text: str) -> str:
    return _WS.sub(" ", text.lower()).strip(_WS_CHARS)


def _score_sentence(sentence: str, role: str) -> int:
    tokens = [t for t in _WS.split(sentence) if t]
    nums = caps = idents = 0
    cue = False
    for i, raw in enumerate(tokens):
        word = raw.strip(_STRIP)
        if not word:
            continue
        if any("0" <= ch <= "9" for ch in word):
            nums += 1
        if i > 0 and _CAP.match(word):
            caps += 1
        if word.lower() in CUES:
            cue = True
        if "/" in raw or "_" in raw or "@" in raw or raw.startswith("http") or "()" in raw:
            idents += 1
    base = min(nums, 4) * 2 + min(caps, 3) * 2 + (3 if cue else 0) + min(idents, 2) * 2
    if base == 0:
        return 0
    score = base + (1 if role == "user" else 0)
    if role in ("tool", "function"):
        score -= TOOL_PENALTY
    return score


def _sentences(text: str):
    out = []
    for piece in _SPLIT.split(text):
        piece = piece.strip(_WS_CHARS)
        if piece:
            out.append(piece)
    return out


def _clip(text: str) -> str:
    if len(text) > BULLET_MAX_CHARS:
        return text[: BULLET_MAX_CHARS - 1] + "\u2026"
    return text


def _truncate_middle(text: str, limit: int) -> str:
    head = (limit * 6) // 10
    tail = limit - head
    cut = len(text) - limit
    return text[:head] + "\n[\u2026 %d chars cut \u2026]\n" % cut + text[len(text) - tail:]


def check_facts(messages, facts):
    """Which of the given strings still appear (case-insensitive) in the messages."""
    haystack = "\n".join(m["content"] for m in messages).lower()
    kept, lost = [], []
    for fact in facts:
        (kept if fact.lower() in haystack else lost).append(fact)
    return {"kept": kept, "lost": lost}


def _validate(messages, budget, keep_last, max_tool_chars):
    if not isinstance(messages, list):
        raise CompactError("messages must be a list")
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise CompactError("message %d is not an object" % i)
        if not isinstance(m.get("role"), str):
            raise CompactError("message %d has no string role" % i)
        if not isinstance(m.get("content"), str):
            raise CompactError(
                "message %d: content must be a string (structured content blocks are not supported)" % i
            )
    for name, value in (("budget", budget), ("keep_last", keep_last), ("max_tool_chars", max_tool_chars)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise CompactError("%s must be an integer" % name)
    if budget < 1:
        raise CompactError("budget must be at least 1")
    if keep_last < 0:
        raise CompactError("keep_last cannot be negative")
    if max_tool_chars < 20:
        raise CompactError("max_tool_chars must be at least 20")


def compact(messages, budget, keep_last=4, pins=(), max_tool_chars=600,
            summary_role="system", checks=()):
    """Return {"messages": [...], "report": {...}} for a history and a token budget."""
    _validate(messages, budget, keep_last, max_tool_chars)
    try:
        pin_res = [re.compile(p, re.IGNORECASE) for p in pins]
    except re.error as exc:
        raise CompactError("bad --pin pattern: %s" % exc)

    n = len(messages)
    entries = []  # working list: {"i", "msg", "state"}
    counts = {"system": 0, "recent": 0, "pinned": 0}
    for i, m in enumerate(messages):
        if m["role"] == "system":
            state = "protected"
            counts["system"] += 1
        elif i >= n - keep_last:
            state = "protected"
            counts["recent"] += 1
        elif m.get("pinned") is True or any(r.search(m["content"]) for r in pin_res):
            state = "protected"
            counts["pinned"] += 1
        else:
            state = "kept"
        entries.append({"i": i, "msg": m, "state": state})

    before = total_tokens(messages)
    final_state = ["kept"] * n  # per original message, for the report
    for e in entries:
        final_state[e["i"]] = e["state"]
    steps = []

    def current():
        return total_tokens(e["msg"] for e in entries)

    # 1. dedupe: keep the latest copy of any repeated message
    if current() > budget:
        start = current()
        seen = set()
        drop = set()
        for e in reversed(entries):
            if e["state"] != "kept":
                continue
            key = (e["msg"]["role"], _normalize(e["msg"]["content"]))
            if not key[1]:
                continue
            if key in seen:
                drop.add(e["i"])
            seen.add(key)
        if drop:
            for i in drop:
                final_state[i] = "duplicate"
            entries = [e for e in entries if e["i"] not in drop]
            steps.append({"name": "dedupe", "messages": len(drop), "saved_tokens": start - current()})

    # 2. truncate long tool output
    if current() > budget:
        start = current()
        cut = 0
        for e in entries:
            m = e["msg"]
            if e["state"] == "kept" and m["role"] in ("tool", "function") and len(m["content"]) > max_tool_chars:
                new = dict(m)
                new["content"] = _truncate_middle(m["content"], max_tool_chars)
                e["msg"] = new
                e["state"] = "truncated"
                final_state[e["i"]] = "truncated"
                cut += 1
        if cut:
            steps.append({"name": "truncate", "messages": cut, "saved_tokens": start - current()})

    # 3. summarize what is left of the old messages
    if current() > budget:
        start = current()
        old = [e for e in entries if e["state"] in ("kept", "truncated")]
        if old:
            bullets = []  # (score, order, text)
            seen_sentences = set()  # a sentence repeated in several messages is listed once
            for pos, e in enumerate(old):
                m = e["msg"]
                scored = []
                for s_idx, s in enumerate(_sentences(m["content"])):
                    norm = _normalize(s)
                    if s.startswith("[\u2026") or norm in seen_sentences:
                        continue
                    seen_sentences.add(norm)
                    sc = _score_sentence(s, m["role"])
                    ntok = len([t for t in _WS.split(s) if t])
                    if sc >= MIN_BULLET_SCORE and (ntok >= 3 or sc >= 4):
                        scored.append((sc, s_idx, s))
                scored.sort(key=lambda x: (-x[0], x[1]))
                for sc, s_idx, s in scored[:SUMMARY_BULLETS_PER_MESSAGE]:
                    bullets.append((sc, pos * 100000 + s_idx, "%s: %s" % (m["role"], _clip(s))))

            old_ids = {e["i"] for e in old}
            others = [e["msg"] for e in entries if e["i"] not in old_ids]
            k = len(old)
            room = budget - total_tokens(others) - OVERHEAD - estimate_tokens(
                "[Compacted: %d earlier messages, key lines kept]\n" % k)
            chosen = []
            used = 0
            for b in sorted(bullets, key=lambda x: (-x[0], x[1])):
                cost = estimate_tokens("- " + b[2] + "\n")
                if used + cost > room:
                    continue
                chosen.append(b)
                used += cost

            def build(items):
                items = sorted(items, key=lambda x: x[1])
                if items:
                    head = "[Compacted: %d earlier messages, key lines kept]" % k
                    return head + "\n" + "\n".join("- " + b[2] for b in items)
                return "[Compacted: %d earlier messages dropped]" % k

            # every bullet was costed with a round-up, so this never exceeds the room
            summary = {"role": summary_role, "content": build(chosen)}

            first = old[0]["i"]
            new_entries = []
            placed = False
            for e in entries:
                if e["i"] in old_ids:
                    if not placed:
                        new_entries.append({"i": first, "msg": summary, "state": "summary"})
                        placed = True
                    final_state[e["i"]] = "summarized"
                else:
                    new_entries.append(e)
            # a summary that cannot fit at all is left out rather than going over budget
            if total_tokens(others) + message_tokens(summary) > budget:
                new_entries = [e for e in new_entries if e["state"] != "summary"]
            entries = new_entries
            steps.append({"name": "summarize", "messages": k, "saved_tokens": start - current()})

    out = [e["msg"] for e in entries]
    after = total_tokens(out)
    report = {
        "budget": budget,
        "before_tokens": before,
        "after_tokens": after,
        "before_messages": n,
        "after_messages": len(out),
        "fits": after <= budget,
        "steps": steps,
        "protected": counts,
        "messages": [
            {"index": i, "role": messages[i]["role"], "tokens": message_tokens(messages[i]), "state": final_state[i]}
            for i in range(n)
        ],
        "facts": check_facts(out, list(checks)),
    }
    return {"messages": out, "report": report}
