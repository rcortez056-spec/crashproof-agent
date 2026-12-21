# Copied unchanged from rcortez056-spec/handoff-watchdog, handoff_watchdog/core.py, at commit 8165aa3.
"""Detect agent handoff loops, repeated messages and wait-for deadlocks.

The watchdog reads a stream of events, one at a time, and reports a finding
the moment a pattern is complete. It never calls a model and never touches
the network; it only looks at the events you give it.

Event shapes (all are plain dicts):

    {"type": "handoff", "from": "planner", "to": "coder", "task": "t1", "message": "..."}
    {"type": "wait", "agent": "coder", "on": "reviewer"}
    {"type": "release", "agent": "coder"}

``type`` may be left out of a handoff, ``task`` and ``message`` are optional.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass

__all__ = ["Finding", "TraceError", "Watchdog", "load_events", "parse_event", "scan"]

HANDOFF, WAIT, RELEASE = "handoff", "wait", "release"
LOOP, REPEAT, DEADLOCK = "handoff_loop", "repeated_message", "deadlock"


class TraceError(ValueError):
    """The trace is not valid input."""


@dataclass(frozen=True)
class Finding:
    kind: str  # handoff_loop | repeated_message | deadlock
    index: int  # 1-based number of the event that completed the pattern
    agents: tuple[str, ...]
    detail: str
    task: str | None = None

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "event": self.index,
            "task": self.task,
            "agents": list(self.agents),
            "detail": self.detail,
        }


def _text(obj: dict, key: str, etype: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TraceError(f"{where}: a {etype} event needs a non-empty text field '{key}'")
    return value.strip()


def parse_event(obj: object, where: str = "event") -> dict:
    """Validate one event and return it in a normal form."""
    if not isinstance(obj, dict):
        raise TraceError(f"{where}: expected a JSON object")
    etype = obj.get("type")
    if etype is None and "from" in obj and "to" in obj:
        etype = HANDOFF
    if etype not in (HANDOFF, WAIT, RELEASE):
        raise TraceError(f"{where}: 'type' must be one of handoff, wait, release")
    task = obj.get("task")
    if task is not None and not isinstance(task, str):
        raise TraceError(f"{where}: 'task' must be text")
    message = obj.get("message")
    if message is not None and not isinstance(message, str):
        raise TraceError(f"{where}: 'message' must be text")
    event: dict = {
        "type": etype,
        "task": task.strip() if task and task.strip() else None,
        "message": message,
    }
    if etype == HANDOFF:
        event["from"] = _text(obj, "from", etype, where)
        event["to"] = _text(obj, "to", etype, where)
    elif etype == WAIT:
        event["agent"] = _text(obj, "agent", etype, where)
        event["on"] = _text(obj, "on", etype, where)
    else:
        event["agent"] = _text(obj, "agent", etype, where)
    return event


def load_events(text: str) -> list[dict]:
    """Read a trace written as JSON lines or as one JSON array."""
    if not text.strip():
        raise TraceError("the trace has no events")
    if text.lstrip().startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise TraceError(f"invalid JSON ({exc.msg}, line {exc.lineno})") from None
        if not data:
            raise TraceError("the trace has no events")
        return [parse_event(obj, f"event {i}") for i, obj in enumerate(data, 1)]
    events = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceError(f"line {lineno}: invalid JSON ({exc.msg})") from None
        events.append(parse_event(obj, f"line {lineno}"))
    return events


def _canonical(block: tuple) -> tuple:
    """The same cycle always gets the same form, wherever it starts."""
    return min(block[i:] + block[:i] for i in range(len(block)))


def _route(block: tuple) -> str:
    chained = all(block[i][1] == block[(i + 1) % len(block)][0] for i in range(len(block)))
    if chained:
        names = [block[0][0]] + [hop[1] for hop in block]
        return " -> ".join(names)
    return ", ".join(f"{a} -> {b}" for a, b in block)


class Watchdog:
    """Feed events to ``observe``; it returns the findings each one completes.

    min_repeats   how many times in a row a route must repeat to count as a loop
    max_cycle     the longest route (in handoffs) that is checked for repeating
    same_message  how many identical messages on one route count as no progress
    """

    def __init__(self, min_repeats: int = 3, max_cycle: int = 6, same_message: int = 3):
        for name, value, low in (
            ("min_repeats", min_repeats, 2),
            ("max_cycle", max_cycle, 1),
            ("same_message", same_message, 2),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} must be a whole number of at least {low}")
        self.min_repeats = min_repeats
        self.max_cycle = max_cycle
        self.same_message = same_message
        self.events_seen = 0
        self._hops: dict[str | None, deque] = {}
        self._active_loop: dict[str | None, tuple | None] = {}
        self._msg_counts: dict[tuple, int] = {}
        self._waits: dict[str, set[str]] = {}
        self._reported_deadlocks: set[frozenset] = set()

    def observe(self, event: dict) -> list[Finding]:
        ev = parse_event(event, f"event {self.events_seen + 1}")
        self.events_seen += 1
        index = self.events_seen
        if ev["type"] == HANDOFF:
            return self._on_handoff(ev, index)
        if ev["type"] == WAIT:
            return self._on_wait(ev, index)
        return self._on_release(ev)

    # -- handoffs ---------------------------------------------------------

    def _periodic_tail(self, hops: deque) -> tuple | None:
        """The shortest route that fills the end of the history `min_repeats` times."""
        history = list(hops)
        for size in range(1, self.max_cycle + 1):
            need = size * self.min_repeats
            if len(history) < need:
                break
            tail = history[-need:]
            block = tail[:size]
            if all(tail[i] == block[i % size] for i in range(need)):
                return tuple(block)
        return None

    def _on_handoff(self, ev: dict, index: int) -> list[Finding]:
        found: list[Finding] = []
        task = ev["task"]
        hop = (ev["from"], ev["to"])

        hops = self._hops.setdefault(task, deque(maxlen=self.max_cycle * self.min_repeats))
        hops.append(hop)
        block = self._periodic_tail(hops)
        key = _canonical(block) if block else None
        if key is not None and key != self._active_loop.get(task):
            agents = tuple(dict.fromkeys(name for pair in block for name in pair))
            found.append(
                Finding(
                    LOOP,
                    index,
                    agents,
                    f"{_route(block)} repeated {self.min_repeats} times with nothing else in between",
                    task,
                )
            )
        self._active_loop[task] = key

        text = ev["message"]
        if text and text.strip():
            normal = " ".join(text.split()).lower()
            digest = hashlib.sha256(normal.encode("utf-8")).hexdigest()
            msg_key = (task, hop, digest)
            count = self._msg_counts.get(msg_key, 0) + 1
            self._msg_counts[msg_key] = count
            if count == self.same_message:
                found.append(
                    Finding(
                        REPEAT,
                        index,
                        hop,
                        f"{hop[0]} sent {hop[1]} the same message {count} times, so nothing new was added",
                        task,
                    )
                )
        return found

    # -- waits ------------------------------------------------------------

    def _path(self, start: str, goal: str) -> list[str] | None:
        """A path of waits from `start` to `goal`, or None."""
        stack = [(start, [start])]
        seen: set[str] = set()
        while stack:
            node, path = stack.pop()
            if node == goal:
                return path
            if node in seen:
                continue
            seen.add(node)
            for nxt in sorted(self._waits.get(node, ()), reverse=True):
                stack.append((nxt, path + [nxt]))
        return None

    def _on_wait(self, ev: dict, index: int) -> list[Finding]:
        agent, on = ev["agent"], ev["on"]
        self._waits.setdefault(agent, set()).add(on)
        path = self._path(on, agent)
        if path is None:
            return []
        members = tuple([agent] + path[:-1])
        key = frozenset(members)
        if key in self._reported_deadlocks:
            return []
        self._reported_deadlocks.add(key)
        cycle = " -> ".join([agent] + path)
        return [
            Finding(
                DEADLOCK,
                index,
                members,
                f"{cycle}: each one is waiting on the next, so none of them can continue",
                ev["task"],
            )
        ]

    def _on_release(self, ev: dict) -> list[Finding]:
        agent = ev["agent"]
        self._waits.pop(agent, None)
        self._reported_deadlocks = {k for k in self._reported_deadlocks if agent not in k}
        return []


def scan(events, **options) -> list[Finding]:
    """Run a whole list of events through a fresh Watchdog."""
    dog = Watchdog(**options)
    found: list[Finding] = []
    for event in events:
        found.extend(dog.observe(event))
    return found
