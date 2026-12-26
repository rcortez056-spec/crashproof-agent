"""Replay recorded Claude replies through the agent loop. No model is called.

    python examples/live/replay_live.py
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from crashproof_agent import Agent, Tool  # noqa: E402

TASKS = {
    "arrival": "Tell Ana (ana@example.com) when order 1042 arrives.",
    "shipped": "Email Ana (ana@example.com) that order 1042 has shipped, with its listed arrival date.",
}


class Needed(BaseException):
    """There is no recorded reply for this prompt yet."""


def lookup_order(order_id: str) -> dict:
    """Look up an order. args: order_id (string)."""
    return {"order_id": order_id, "status": "shipped", "arrives": "Dec 23"}


def play(task: str, replies: list) -> tuple:
    sent, left = [], iter(replies)

    def send_email(to: str, body: str) -> dict:
        """Send one email. args: to (string), body (string)."""
        sent.append(to)
        return {"sent": True, "to": to}

    def model(prompt: str) -> str:
        try:
            return next(left)
        except StopIteration:
            raise Needed(prompt) from None

    with tempfile.TemporaryDirectory() as folder:
        agent = Agent(model, {"lookup_order": lookup_order, "send_email": Tool(send_email, effect=True)},
                      Path(folder) / "ledger.jsonl", cache=None)
        try:
            return agent.run(task), sent
        finally:
            agent.close()


if __name__ == "__main__":
    for number, run in enumerate(json.loads((HERE / "replies.json").read_text()), 1):
        try:
            result, sent = play(TASKS[run["task"]], run["replies"])
        except Needed as need:
            print(f"--- run {number} needs a reply to:\n{need}")
            continue
        print(f"run {number} ({run['task']}): {result.status} | model calls {result.model_calls} | tool calls {result.tool_calls}"
              f" | repaired {result.repaired_replies} | rejected {result.rejected_replies}"
              f" | blocked repeats {result.blocked_duplicates} | emails sent {len(sent)}")
        print(f"  answer: {result.answer or result.reason}")
