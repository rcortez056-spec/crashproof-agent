"""The built-in demo: stub agents and stub actions, so nothing real is contacted."""

from __future__ import annotations

from .runner import Act, Done, Handoff, Runner


def planner(message, ctx):
    if message.startswith("Approved"):
        return Done("welcome email approved")
    return Handoff("writer", message)


def writer(message, ctx):
    return Act(
        "send_email", "welcome-1042", {"to": "dana@example.com"},
        then=lambda res: Handoff("reviewer", f"send_email {res['status'].lower()}."),
    )


def reviewer(message, ctx):
    return Handoff("planner", "Approved." if "success" in message else "Approved, nothing was sent twice.")


def dev(message, ctx):
    return Handoff("qa", f"Done, attempt {ctx.turn}.")


def qa(message, ctx):
    return Handoff("dev", "Tests are missing. Fix and resubmit.")


def send_email(payload):
    return {"delivered_to": payload["to"]}


def make_runner(ledger_path, **options) -> Runner:
    agents = {"planner": planner, "writer": writer, "reviewer": reviewer, "dev": dev, "qa": qa}
    return Runner(agents, {"send_email": send_email}, ledger_path, **options)
