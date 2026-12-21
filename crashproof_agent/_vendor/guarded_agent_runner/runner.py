"""Take turns between agents, and put every step through the guard, the watchdog and the ledger.

An agent is a plain function: ``agent(message, ctx) -> move``. A move is one of

    Handoff(to, message)         pass the work to another agent
    Act(action, key, payload)    run a guarded action, then continue with ``then``
    Done(result)                 finish the run

``Act.then`` is a move, or a function that takes the guard's result and returns a move.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .guard import GuardEngine, StateStore
from .ledger import Ledger
from .watchdog import Finding, Watchdog

__all__ = ["Act", "Ctx", "Done", "Handoff", "RunHalted", "RunResult", "Runner"]


@dataclass(frozen=True)
class Handoff:
    to: str
    message: str = ""


@dataclass(frozen=True)
class Done:
    result: Any = None


@dataclass(frozen=True)
class Act:
    action: str
    key: str
    payload: dict
    then: Any = None  # a move, a function (guard result -> move), or None to finish


class RunHalted(Exception):
    """Raised inside an agent turn when the watchdog stops the run."""

    def __init__(self, findings: list[Finding]):
        super().__init__("; ".join(f.detail for f in findings))
        self.findings = findings


@dataclass
class RunResult:
    status: str  # done | halted | error
    turns: int
    route: list[str]  # the agent that took each turn, in order
    result: Any = None
    reason: str | None = None
    findings: list[Finding] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)  # the guard's result for every Act
    ledger_count: int = 0
    ledger_head: str = ""


class Ctx:
    """What an agent can see during its turn."""

    def __init__(self, run: "_Run"):
        self._run = run
        self.task = run.task
        self.turn = 0
        self.agent = ""
        self.results: list[dict] = []  # every guard result so far in this run

    @property
    def last_result(self) -> dict | None:
        return self.results[-1] if self.results else None

    def wait_on(self, other: str) -> None:
        """Say this agent cannot go on until `other` acts. Raises RunHalted on a deadlock."""
        self._run.wait(self.agent, other)

    def release(self) -> None:
        """Say this agent is no longer waiting."""
        self._run.release(self.agent)


def _plain(value: Any) -> Any:
    """Make a value safe to write into the ledger as JSON."""
    return json.loads(json.dumps(value, default=str))


class Runner:
    """Holds the agents, the actions, the guard's state and the ledger file.

    agents        name -> function
    actions       name -> function that takes the payload dict and returns a JSON-friendly result
    ledger_path   the tamper-evident log, one file, appended to
    state_path    SQLite file for the guard; the default keeps it in memory for the life of the Runner
    max_turns     a hard stop so a run always ends
    """

    def __init__(self, agents: dict[str, Callable], actions: dict[str, Callable], ledger_path,
                 state_path: str = ":memory:", max_turns: int = 50, ledger_key: bytes | None = None,
                 watchdog_options: dict | None = None):
        if not agents:
            raise ValueError("at least one agent is needed")
        if not isinstance(max_turns, int) or isinstance(max_turns, bool) or max_turns < 1:
            raise ValueError("max_turns must be a whole number of at least 1")
        self.agents = dict(agents)
        self.max_turns = max_turns
        self.watchdog_options = dict(watchdog_options or {})
        Watchdog(**self.watchdog_options)  # fail now, not mid-run, on bad settings
        self.guard = GuardEngine(StateStore(state_path), actions)
        self.ledger = Ledger(ledger_path, key=ledger_key)

    def close(self) -> None:
        """Close the guard's database connection. The ledger file is never held open."""
        self.guard.store._conn.close()

    def __enter__(self) -> "Runner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def run(self, task: str, start: str, message: str = "") -> RunResult:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be non-empty text")
        if start not in self.agents:
            raise ValueError(f"unknown start agent '{start}'")
        return _Run(self, task.strip()).execute(start, message)


class _Run:
    def __init__(self, runner: Runner, task: str):
        self.runner = runner
        self.task = task
        self.watchdog = Watchdog(**runner.watchdog_options)
        self.ctx = Ctx(self)
        self.route: list[str] = []

    # -- ledger helpers -----------------------------------------------------

    def log(self, agent: str, action: str, data: dict) -> None:
        self.runner.ledger.append(agent, action, _plain({"task": self.task, **data}))

    def result(self, status: str, result: Any = None, reason: str | None = None,
               findings: list[Finding] | None = None) -> RunResult:
        count, head = self.runner.ledger.head()
        return RunResult(status, len(self.route), list(self.route), result, reason,
                         list(findings or []), list(self.ctx.results), count, head)

    def halt(self, findings: list[Finding]) -> RunResult:
        self.log("watchdog", "halt", {"findings": [f.to_dict() for f in findings]})
        reason = "; ".join(f.detail for f in findings)
        return self.result("halted", reason=reason, findings=findings)

    # -- waits (for agents that model concurrent work) ----------------------

    def wait(self, agent: str, other: str) -> None:
        found = self.watchdog.observe({"type": "wait", "agent": agent, "on": other, "task": self.task})
        self.log(agent, "wait", {"on": other})
        if found:
            raise RunHalted(found)

    def release(self, agent: str) -> None:
        self.watchdog.observe({"type": "release", "agent": agent, "task": self.task})
        self.log(agent, "release", {})

    # -- the loop -----------------------------------------------------------

    def execute(self, start: str, message: str) -> RunResult:
        self.log("runner", "run_started", {"start": start, "message": message})
        current, text = start, message
        for turn in range(1, self.runner.max_turns + 1):
            self.ctx.turn, self.ctx.agent = turn, current
            self.route.append(current)
            try:
                move = self.runner.agents[current](text, self.ctx)
            except RunHalted as halted:
                return self.halt(halted.findings)
            except Exception as exc:  # noqa: BLE001 - an agent crash ends the run, and is recorded
                reason = f"{type(exc).__name__}: {exc}"
                self.log(current, "agent_error", {"error": reason})
                return self.result("error", reason=f"agent '{current}' failed: {reason}")

            if isinstance(move, Act):
                move = self._act(current, move)
            if isinstance(move, Done):
                self.log(current, "done", {"result": move.result})
                self.log("runner", "run_finished", {"status": "done", "turns": turn})
                return self.result("done", result=move.result)
            if not isinstance(move, Handoff):
                reason = f"agent '{current}' returned {type(move).__name__}, not Handoff, Act or Done"
                self.log(current, "agent_error", {"error": reason})
                return self.result("error", reason=reason)
            if move.to not in self.runner.agents:
                reason = f"agent '{current}' handed off to unknown agent '{move.to}'"
                self.log(current, "agent_error", {"error": reason})
                return self.result("error", reason=reason)

            self.log(current, "handoff", {"to": move.to, "message": move.message})
            found = self.watchdog.observe(
                {"type": "handoff", "from": current, "to": move.to, "task": self.task, "message": move.message})
            if found:
                return self.halt(found)
            current, text = move.to, move.message

        reason = f"turn limit of {self.runner.max_turns} reached"
        self.log("runner", "halt", {"reason": reason})
        return self.result("halted", reason=reason)

    def _act(self, agent: str, act: Act):
        outcome = self.runner.guard.submit(
            {"idempotency_key": act.key, "action": act.action, "payload": act.payload})
        self.ctx.results.append(outcome)
        self.log(agent, "action", {
            "action": act.action, "key": act.key, "status": outcome["status"],
            "tx_id": outcome["tx_id"], "result": outcome["result"], "error": outcome["error"]})
        then = act.then
        if callable(then):
            then = then(outcome)
        return Done() if then is None else then
