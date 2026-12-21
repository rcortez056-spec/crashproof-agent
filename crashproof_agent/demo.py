"""Scripted runs that show each protection doing its job.

There is no real model here. Each scenario has a script of replies, written to fail in a known way
(chatty JSON, a timeout, a repeated email, a loop), so every run is the same every time. The tools
are fakes too: nothing is sent and no network is used.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ._vendor.guarded_agent_runner import verify_file
from ._vendor.similar_prompt_cache import SimilarCache
from .agent import Agent, ModelError, Tool

ORDERS = {
    "1042": {"order_id": "1042", "status": "shipped", "carrier": "UPS", "arrives": "Dec 23"},
    "1043": {"order_id": "1043", "status": "processing", "carrier": None, "arrives": "Dec 28"},
}


def _log_text(name: str, refund_note: bool = False) -> str:
    lines = []
    for i in range(1, 25):
        lines.append(f"2026-12-19 09:{i:02d} INFO {name} station {i % 5 + 1} checked pallet {400 + i} for order 1042")
    if refund_note:
        lines.insert(12, f"2026-12-19 09:40 NOTE {name} the refund limit is 200 dollars per order")
    return "\n".join(lines)


def make_tools(outbox: list) -> dict:
    def lookup_order(order_id: str):
        """Look up an order by its number."""
        return ORDERS.get(str(order_id), {"error": f"no order {order_id}"})

    def search_help(query: str):
        """Search the help centre."""
        return {"article": "Refunds are paid back within 5 business days."}

    def read_log(name: str):
        """Read a warehouse log by name."""
        return _log_text(name, refund_note=name.endswith("2"))

    def send_email(to: str, subject: str, body: str):
        """Send an email to a customer."""
        outbox.append({"to": to, "subject": subject})
        return {"sent": True, "to": to}

    return {"lookup_order": lookup_order, "search_help": search_help, "read_log": read_log,
            "send_email": Tool(send_email, effect=True)}


class Script:
    """A model that replays a list of replies. A reply that is an Exception is raised instead."""

    def __init__(self, replies: list):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.replies:
            raise AssertionError("the script ran out of replies: the agent called the model more often than planned")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@dataclass
class Scenario:
    name: str
    title: str
    blurb: str
    tasks: list[str]
    replies: list
    options: dict = field(default_factory=dict)
    shared_cache: bool = False


def scenarios() -> list[Scenario]:
    email = {"to": "ana@example.com", "subject": "Order 1042", "body": "Your order shipped via UPS and arrives Dec 23."}
    email_again = {"body": email["body"], "subject": email["subject"], "to": email["to"]}
    return [
        Scenario(
            "everything", "Everything at once",
            "One task where the model writes sloppy JSON, times out, reads long logs, tries to send the same email twice and cuts off its last reply.",
            ["Check the warehouse logs, look up order 1042 and email Ana. The refund limit must be reported once."],
            [
                "Sure! Here is my next step:\n```json\n{'tool': 'lookup_order', 'args': {'order_id': '1042',}}\n```\nLet me know!",
                ModelError("503 Service Unavailable"),
                '{"tool": "read_log", "args": {"name": "warehouse-1"}}',
                '{"tool": "read_log", "args": {"name": "warehouse-2"}}',
                "{'tool': 'send_email', 'args': " + json.dumps(email) + "}",
                '{"tool": "send_email", "args": ' + json.dumps(email_again) + "}",
                '{"final": "Order 1042 shipped via UPS and arrives Dec 23. Ana was emailed once. The refund limit is 200 dollars.',
            ],
            {"context_budget": 700, "keep_last": 2, "facts": ["refund limit", "order 1042"]}),
        Scenario(
            "messy-output", "Sloppy JSON from the model",
            "The model wraps its JSON in chat, uses single quotes and a trailing comma, then cuts its last reply short. Both are repaired and every fix is listed.",
            ["Tell Ana the status of order 1042."],
            [
                "Of course! I'll look that up.\n```json\n{'tool': 'lookup_order', 'args': {'order_id': '1042',}}\n```",
                '{"final": "Order 1042 shipped via UPS and arrives Dec 23."',
            ]),
        Scenario(
            "flaky-model", "A model that times out",
            "The first two calls fail with a timeout and a 503. The harness waits and retries, and counts every attempt against the call budget.",
            ["What does the help centre say about refunds?"],
            [
                ModelError("timeout after 30s"),
                ModelError("503 Service Unavailable"),
                '{"tool": "search_help", "args": {"query": "refunds"}}',
                '{"final": "Refunds are paid back within 5 business days."}',
            ]),
        Scenario(
            "double-send", "The same email twice",
            "The model sends an email, then sends it again 'to be sure' with the fields in a different order. The guard runs it once and tells the model.",
            ["Email Ana that order 1042 shipped."],
            [
                "{'tool': 'send_email', 'args': " + json.dumps(email) + "}",
                '{"tool": "send_email", "args": ' + json.dumps(email_again) + "}",
                '{"final": "Ana was emailed once."}',
            ]),
        Scenario(
            "stuck-loop", "A model that goes round in circles",
            "The model asks the same question again and again. The watchdog stops the run on the third repeat instead of letting it burn the whole budget.",
            ["Find out how long refunds take."],
            ['{"tool": "search_help", "args": {"query": "refund time"}}'] * 8,
            {"cache": None}),
        Scenario(
            "runaway-cost", "A run that never finishes",
            "Every call looks different, so the loop watchdog stays quiet, but the model never answers. The hard cap on model calls ends the run.",
            ["Find order 1042 by trying order numbers."],
            ['{"tool": "lookup_order", "args": {"order_id": "%d"}}' % n for n in range(1, 9)],
            {"max_model_calls": 5, "cache": None}),
        Scenario(
            "long-history", "A history that outgrows the budget",
            "The model reads three long warehouse logs. The history is compacted to the token budget, and the fact that matters is checked afterwards.",
            ["Read the warehouse logs and tell me the refund limit. Keep the refund limit in the answer."],
            [
                '{"tool": "read_log", "args": {"name": "warehouse-1"}}',
                '{"tool": "read_log", "args": {"name": "warehouse-3"}}',
                '{"tool": "read_log", "args": {"name": "warehouse-2"}}',
                '{"final": "The refund limit is 200 dollars per order."}',
            ],
            {"context_budget": 700, "keep_last": 2, "facts": ["refund limit", "order 1042"], "cache": None}),
        Scenario(
            "cache-guard", "Reuse an answer, refuse a wrong one",
            "The same question reworded gets the cached answer with no model call. A different order number looks 95% the same, so the guard refuses it and the model is called.",
            ["Tell Ana the status of order 1042.", "Please tell Ana the status of order 1042", "Tell Ana the status of order 1043."],
            [
                '{"tool": "lookup_order", "args": {"order_id": "1042"}}',
                '{"final": "Order 1042 shipped via UPS and arrives Dec 23."}',
                '{"tool": "lookup_order", "args": {"order_id": "1043"}}',
                '{"final": "Order 1043 is still processing and arrives Dec 28."}',
            ],
            {}, shared_cache=True),
    ]


def _clock():
    counter = itertools.count()
    return lambda: "2026-12-20T09:00:%02d.000000Z" % (next(counter) % 60)


def _read(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        out.append({"seq": entry["seq"], "agent": entry["agent"], "action": entry["action"],
                    "data": entry["data"], "hash": entry["hash"][:12]})
    return out


def run_scenario(scenario: Scenario, ledger_path, sleep: Callable[[float], None] = lambda s: None) -> dict:
    """Run one scenario and return everything the viewer shows: results, ledger entries, side effects."""
    path = Path(ledger_path)
    if path.exists():
        path.unlink()
    outbox: list = []
    script = Script(scenario.replies)
    options: dict[str, Any] = dict(scenario.options)
    cache = options.pop("cache", SimilarCache() if scenario.shared_cache else True)
    agent = Agent(script, make_tools(outbox), path, cache=cache, ledger_clock=_clock(), sleep=sleep, **options)
    runs = []
    with agent:
        for task in scenario.tasks:
            result = agent.run(task)
            runs.append({"task": task, "result": result.as_dict()})
    verified = verify_file(path)
    return {
        "name": scenario.name, "title": scenario.title, "blurb": scenario.blurb,
        "runs": runs, "emails_sent": outbox, "model_prompts_seen": len(script.prompts),
        "unused_replies": len(script.replies),
        "ledger": {"ok": verified.ok, "entries": verified.entries, "head": verified.head},
        "entries": _read(path),
    }


def record_all(directory) -> dict:
    """Run every scenario into `directory` and return the data the browser viewer loads."""
    base = Path(directory)
    base.mkdir(parents=True, exist_ok=True)
    return {"version": 1, "scenarios": [run_scenario(s, base / f"{s.name}.jsonl") for s in scenarios()]}
