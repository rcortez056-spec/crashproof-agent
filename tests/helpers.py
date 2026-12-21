import json
from pathlib import Path

from crashproof_agent import Agent, Tool

OPEN = []  # agents made by make(); the test base class closes them


class Script:
    """A model that replays a list of replies; an Exception in the list is raised."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if not self.replies:
            raise AssertionError("the script ran out of replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(tool, **args):
    return json.dumps({"tool": tool, "args": args})


def final(text):
    return json.dumps({"final": text})


def make(tmp, replies, tools=None, **options):
    """Build an Agent over a Script. Returns (agent, script, ledger_path)."""
    script = Script(replies)
    path = Path(tmp) / "ledger.jsonl"
    options.setdefault("sleep", lambda s: None)
    tools = tools or {"echo": lambda text: {"echo": text}}
    agent = Agent(script, tools, path, **options)
    OPEN.append(agent)
    return agent, script, path


def actions(path):
    return [json.loads(line)["action"] for line in Path(path).read_text().splitlines()]
