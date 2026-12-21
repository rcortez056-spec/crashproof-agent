"""Run an agent on a scripted model. Replace `model` with a function that calls your own LLM.

    python examples/support_agent.py

The scripted model below makes three mistakes on purpose: it wraps its JSON in chatter,
it tries to send the same email twice, and it forgets to close its last reply.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crashproof_agent import Agent, Tool  # noqa: E402

sent = []


def lookup_order(order_id: str) -> dict:
    return {"order_id": order_id, "status": "shipped", "arrives": "Dec 23"}


def send_email(to: str, body: str) -> dict:
    sent.append((to, body))
    return {"sent": True, "to": to}


replies = iter([
    "Sure! Here you go:\n```json\n{'tool': 'lookup_order', 'args': {'order_id': '1042',}}\n```",
    json.dumps({"tool": "send_email", "args": {"to": "ana@example.com", "body": "Arrives Dec 23."}}),
    json.dumps({"tool": "send_email", "args": {"to": "ana@example.com", "body": "Arrives Dec 23."}}),
    '{"final": "Ana was told her order arrives Dec 23."',
])


def model(prompt: str) -> str:
    """Your real model call goes here. It takes the prompt text and returns the reply text."""
    return next(replies)


with tempfile.TemporaryDirectory() as folder:
    agent = Agent(
        model,
        {"lookup_order": lookup_order, "send_email": Tool(send_email, effect=True)},
        Path(folder) / "ledger.jsonl",
        cache=None,
    )
    result = agent.run("Tell Ana when order 1042 arrives.")
    agent.close()

print(result.status, "-", result.answer)
print("emails sent:", len(sent))
print("repaired replies:", result.repaired_replies, "| blocked repeats:", result.blocked_duplicates)
