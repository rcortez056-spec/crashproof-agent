"""A tool-using agent loop that puts every step through five protections.

The model is any function ``model(prompt: str) -> str`` that returns text. Each step:

    1. compact     the history is shrunk to a token budget (context-compactor)
    2. cache       a near-identical earlier prompt reuses its answer, unless the guard says no
                   (similar-prompt-cache)
    3. call        the model is called with retries and a hard cap on calls
    4. repair      the reply is repaired into valid JSON and every fix is recorded (json-repair)
    5. act         a tool that changes the world runs at most once per exact call (guard), and a
                   loop watchdog stops the run when the agent goes round in circles
                   (guarded-agent-runner, which carries the handoff-watchdog logic)

Everything that happens is written to a tamper-evident ledger file.

The model replies with one JSON object:

    {"tool": "name", "args": {...}}      call a tool
    {"final": "the answer"}              finish
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ._vendor.context_compactor import compact, total_tokens
from ._vendor.guarded_agent_runner import GuardEngine, Ledger, StateStore, Watchdog
from ._vendor.json_repair import repair
from ._vendor.similar_prompt_cache import SimilarCache

__all__ = ["Agent", "AgentResult", "ModelError", "Tool"]

REPLY_FORMAT = (
    'Reply with exactly one JSON object and nothing else: {"tool": "<name>", "args": {...}} '
    'to call a tool, or {"final": "<answer>"} when you are done.'
)


class ModelError(Exception):
    """Raise this from a model function for a failure that is worth retrying (timeout, 5xx)."""


@dataclass(frozen=True)
class Tool:
    """A function the agent may call.

    fn           called with the model's args as keyword arguments, returns a JSON-friendly value
    effect       True if it changes the world (send, pay, write). It then runs at most once per
                 exact call, however many times the model asks.
    description  one line shown to the model; defaults to the first line of the docstring
    """

    fn: Callable[..., Any]
    effect: bool = False
    description: str = ""


@dataclass
class AgentResult:
    status: str  # done | halted | error
    answer: str | None
    reason: str | None
    steps: int
    model_calls: int = 0
    tool_calls: int = 0
    cache_hits: int = 0
    retries: int = 0
    repaired_replies: int = 0
    rejected_replies: int = 0
    compactions: int = 0
    blocked_duplicates: int = 0
    findings: list = field(default_factory=list)
    ledger_count: int = 0
    ledger_head: str = ""

    def as_dict(self) -> dict:
        data = dict(self.__dict__)
        data["findings"] = [f.to_dict() for f in self.findings]
        return data


class _Stop(Exception):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\u2026"


def _ordinal(tx_id: str) -> str:
    """The guard's transaction ids start with a clock reading. The ordinal at the end is enough to
    tell two calls apart, and it keeps the ledger the same from one run to the next."""
    return "tx-" + tx_id.rsplit("-", 1)[-1]


def _positive(name: str, value: Any, low: int = 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < low:
        raise ValueError(f"{name} must be a whole number of at least {low}")
    return value


class Agent:
    """Holds the model, the tools, the protections' settings and the ledger file.

    model            function(prompt) -> text; raise ModelError for a retryable failure
    tools            name -> function, or name -> Tool(fn, effect=True) for a side effect
    ledger_path      the tamper-evident log, one file, appended to
    system           the instruction shown to the model before the task
    cache            a SimilarCache to share between runs, True for a private one, or None for none
    context_budget   token budget for the history; it is compacted when it grows past this
    max_steps        loop turns before the run is stopped
    max_model_calls  hard cap on model calls (every retry counts)
    max_retries      extra tries for a call that raised ModelError
    max_bad_replies  unusable replies in a row before the run is stopped
    pins             regex patterns for messages the compactor must never touch
    facts            strings reported as kept or lost whenever the history is compacted
    watchdog_options settings for the loop watchdog (min_repeats, max_cycle, same_message)
    sleep            used between retries; pass a no-op in tests
    """

    def __init__(self, model: Callable[[str], str], tools: dict[str, Any], ledger_path, *,
                 system: str = "You are a careful assistant that finishes the task using the tools.",
                 cache: SimilarCache | bool | None = True, context_budget: int = 800,
                 max_steps: int = 12, max_model_calls: int = 20, max_retries: int = 2,
                 max_bad_replies: int = 3, keep_last: int = 4, pins=(), facts=(),
                 watchdog_options: dict | None = None, ledger_key: bytes | None = None,
                 ledger_clock=None, sleep: Callable[[float], None] = time.sleep,
                 retry_delay: float = 0.5):
        if not callable(model):
            raise ValueError("model must be a function that takes a prompt and returns text")
        if not tools:
            raise ValueError("at least one tool is needed")
        self.model = model
        self.system = system
        self.context_budget = _positive("context_budget", context_budget, 20)
        self.max_steps = _positive("max_steps", max_steps)
        self.max_model_calls = _positive("max_model_calls", max_model_calls)
        self.max_retries = _positive("max_retries", max_retries, 0)
        self.max_bad_replies = _positive("max_bad_replies", max_bad_replies)
        self.keep_last = _positive("keep_last", keep_last, 0)
        self.pins = tuple(pins)
        self.facts = tuple(facts)
        self.watchdog_options = dict(watchdog_options or {})
        Watchdog(**self.watchdog_options)  # fail now, not mid-run, on bad settings
        self.sleep = sleep
        self.retry_delay = retry_delay

        self.tools: dict[str, Tool] = {}
        for name, item in tools.items():
            tool = item if isinstance(item, Tool) else Tool(item)
            if not callable(tool.fn):
                raise ValueError(f"tool '{name}' is not callable")
            self.tools[name] = tool
        effects = {name: (lambda payload, fn=t.fn: fn(**payload))
                   for name, t in self.tools.items() if t.effect}
        self.guard = GuardEngine(StateStore(":memory:"), effects)

        if cache is True:
            cache = SimilarCache()
        # not `cache or None`: an empty SimilarCache has length 0 and would count as false
        self.cache = None if cache is None or cache is False else cache
        kwargs = {"key": ledger_key}
        if ledger_clock is not None:
            kwargs["clock"] = ledger_clock
        self.ledger = Ledger(ledger_path, **kwargs)
        names = sorted(self.tools)
        self._namespace = hashlib.sha256(_canon([system, names]).encode()).hexdigest()[:16]
        self._runs = 0
        self._run_id = ""

    # -- public -------------------------------------------------------------

    def run(self, task: str) -> AgentResult:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be non-empty text")
        task = task.strip()
        self._runs += 1
        self._run_id = f"run-{self._runs}"
        result = AgentResult("halted", None, None, 0)
        watchdog = Watchdog(**self.watchdog_options)
        messages = [{"role": "user", "content": task, "pinned": True}]
        bad_streak = 0
        self._log("agent", "run_started", {"task": task, "context_budget": self.context_budget,
                                           "max_model_calls": self.max_model_calls})
        try:
            for step in range(1, self.max_steps + 1):
                result.steps = step
                messages = self._compact(messages, result, step)
                prompt = self._render(messages)
                reply = self._reply(prompt, result, step)
                move, fixes, problem = self._parse(reply)
                if problem:
                    result.rejected_replies += 1
                    self._log("repair", "reply_rejected", {"step": step, "reason": problem,
                                                           "reply": _short(str(reply), 300)})
                    bad_streak += 1
                    if bad_streak >= self.max_bad_replies:
                        raise _Stop("halted", f"the model gave {bad_streak} unusable replies in a row")
                    messages += self._bad_reply(reply, problem)
                    continue
                if fixes:
                    result.repaired_replies += 1
                    self._log("repair", "reply_repaired", {
                        "step": step, "fixes": [{"kind": f.kind, "line": f.line, "col": f.col,
                                                 "detail": f.detail} for f in fixes],
                        "before": _short(reply, 400), "after": _canon(move)})
                if "final" in move:
                    self._remember(prompt, reply, result)
                    self._log("agent", "done", {"step": step, "answer": move["final"]})
                    result.status, result.answer = "done", move["final"]
                    return self._finish(result)
                name, args = move["tool"], move["args"]
                if name not in self.tools:
                    result.rejected_replies += 1
                    bad_streak += 1
                    note = f"unknown tool '{name}'. Available: {', '.join(sorted(self.tools))}"
                    self._log("agent", "reply_rejected", {"step": step, "reason": note, "reply": _canon(move)})
                    if bad_streak >= self.max_bad_replies:
                        raise _Stop("halted", f"the model gave {bad_streak} unusable replies in a row")
                    messages += [{"role": "assistant", "content": _canon(move)},
                                 {"role": "tool", "content": f"error: {note}"}]
                    continue
                self._remember(prompt, reply, result)
                bad_streak = 0
                outcome = self._use_tool(name, args, result, step)
                messages += [{"role": "assistant", "content": _canon(move)},
                             {"role": "tool", "content": f"{name} -> {outcome}"}]
                node = f"{name}#{hashlib.sha256(_canon(args).encode()).hexdigest()[:6]}"
                found = []
                for event in ({"type": "handoff", "from": "agent", "to": node, "task": self._run_id,
                               "message": _canon(args)},
                              {"type": "handoff", "from": node, "to": "agent", "task": self._run_id,
                               "message": _short(outcome, 200)}):
                    found += watchdog.observe(event)
                if found:
                    result.findings = found
                    self._log("watchdog", "loop_halt", {"step": step, "findings": [f.to_dict() for f in found]})
                    raise _Stop("halted", "loop detected: " + "; ".join(f.detail for f in found))
            raise _Stop("halted", f"step limit of {self.max_steps} reached")
        except _Stop as stop:
            self._log("agent", "stopped", {"status": stop.status, "reason": stop.reason})
            result.status, result.reason = stop.status, stop.reason
            return self._finish(result)

    def close(self) -> None:
        self.guard.store._conn.close()

    def __enter__(self) -> "Agent":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- steps --------------------------------------------------------------

    def _log(self, who: str, action: str, data: dict) -> None:
        self.ledger.append(who, action, {"run": self._run_id, **data})

    def _finish(self, result: AgentResult) -> AgentResult:
        self._log("agent", "run_finished", {k: v for k, v in result.as_dict().items()
                                            if k not in ("findings", "ledger_count", "ledger_head")})
        result.ledger_count, result.ledger_head = self.ledger.head()
        return result

    def _render(self, messages: list[dict]) -> str:
        lines = ["SYSTEM: " + self.system, "TOOLS:"]
        for name in sorted(self.tools):
            tool = self.tools[name]
            text = tool.description or ((tool.fn.__doc__ or "").strip().splitlines() or [""])[0]
            once = " (changes the world; runs at most once per exact call)" if tool.effect else ""
            lines.append(f"- {name}: {text}{once}")
        lines.append(REPLY_FORMAT)
        for m in messages:
            lines.append(f"{m['role'].upper()}: {m['content']}")
        return "\n".join(lines)

    def _compact(self, messages: list[dict], result: AgentResult, step: int) -> list[dict]:
        if total_tokens(messages) <= self.context_budget:
            return messages
        out = compact(messages, self.context_budget, keep_last=self.keep_last,
                      pins=self.pins, checks=self.facts)
        report = out["report"]
        if report["after_tokens"] >= report["before_tokens"]:
            return messages
        result.compactions += 1
        self._log("compactor", "compacted", {
            "step": step, "budget": report["budget"], "before_tokens": report["before_tokens"],
            "after_tokens": report["after_tokens"], "fits": report["fits"],
            "steps": [{"name": s["name"], "saved_tokens": s["saved_tokens"]} for s in report["steps"]],
            "facts": report["facts"]})
        return out["messages"]

    def _reply(self, prompt: str, result: AgentResult, step: int) -> str:
        if self.cache is not None:
            refused = self.cache.stats["guard_blocked"]
            hit = self.cache.get(prompt, self._namespace)
            # Only step 1 is reported: its prompt holds just the task, so a refusal there means an
            # earlier run asked something close but different. Later prompts also resemble the
            # earlier steps of the same run, which would make the report noise.
            if step == 1 and hit is None and self.cache.stats["guard_blocked"] > refused:
                self._log("cache", "cache_refused", {
                    "step": step, "note": "a similar earlier prompt exists, but its numbers or content words differ"})
            if hit is not None:
                result.cache_hits += 1
                self._log("cache", "cache_hit", {"step": step, "score": hit.score, "exact": hit.exact,
                                                 "matched_prompt": _short(hit.prompt, 200)})
                return hit.response
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            if result.model_calls >= self.max_model_calls:
                raise _Stop("halted", f"model call budget of {self.max_model_calls} reached")
            result.model_calls += 1
            try:
                reply = self.model(prompt)
            except ModelError as exc:
                self._log("model", "model_error", {"step": step, "attempt": attempt, "error": str(exc)})
                if attempt == attempts:
                    raise _Stop("error", f"the model failed {attempts} times in a row: {exc}")
                result.retries += 1
                self.sleep(self.retry_delay * 2 ** (attempt - 1))
                continue
            except Exception as exc:  # noqa: BLE001 - not a retryable failure: stop and record it
                reason = f"{type(exc).__name__}: {exc}"
                self._log("model", "model_crash", {"step": step, "error": reason})
                raise _Stop("error", f"the model raised {reason}")
            self._log("model", "model_call", {"step": step, "attempt": attempt,
                                              "prompt_tokens": total_tokens([{"content": prompt}]),
                                              "reply_chars": len(reply) if isinstance(reply, str) else None})
            return reply
        raise AssertionError("unreachable")

    def _remember(self, prompt: str, reply: str, result: AgentResult) -> None:
        if self.cache is not None:
            self.cache.put(prompt, reply, self._namespace)

    @staticmethod
    def _parse(reply: Any):
        """Return (move, fixes, problem). A move is {"final": text} or {"tool": name, "args": dict}."""
        if not isinstance(reply, str):
            return None, [], f"the model returned {type(reply).__name__}, not text"
        fixed = repair(reply)
        if not fixed.ok:
            return None, [], f"no usable JSON: {fixed.error}"
        value = json.loads(fixed.text)
        if not isinstance(value, dict):
            return None, [], "the reply must be one JSON object"
        if "final" in value and "tool" in value:
            return None, [], "the reply has both 'tool' and 'final'"
        if "final" in value:
            if not isinstance(value["final"], str) or not value["final"].strip():
                return None, [], "'final' must be non-empty text"
            return {"final": value["final"]}, fixed.fixes, None
        if "tool" in value:
            args = value.get("args", {})
            if not isinstance(value["tool"], str) or not isinstance(args, dict):
                return None, [], "'tool' must be text and 'args' an object"
            return {"tool": value["tool"], "args": args}, fixed.fixes, None
        return None, [], "the reply needs a 'tool' or a 'final'"

    @staticmethod
    def _bad_reply(reply: Any, problem: str) -> list[dict]:
        return [{"role": "assistant", "content": _short(str(reply), 300)},
                {"role": "user", "content": f"That reply was not usable: {problem}. {REPLY_FORMAT}"}]

    def _use_tool(self, name: str, args: dict, result: AgentResult, step: int) -> str:
        tool = self.tools[name]
        result.tool_calls += 1
        if tool.effect:
            key = hashlib.sha256(_canon([self._run_id, name, args]).encode()).hexdigest()[:20]
            out = self.guard.submit({"idempotency_key": key, "action": name, "payload": args})
            if out["status"] == "SUCCESS":
                text = _canon(out["result"])
                self._log("guard", "tool_ran", {"step": step, "tool": name, "args": args,
                                                "tx": _ordinal(out["tx_id"]), "result": out["result"]})
                return text
            if out["status"] == "BLOCKED" and "Duplicate" in (out["error"] or ""):
                result.blocked_duplicates += 1
                earlier = out["error"].rsplit(" ", 1)[-1]
                row = self.guard.store.get_transaction(earlier)
                before = row["result_json"] if row else "unknown"
                label = _ordinal(earlier)
                self._log("guard", "duplicate_blocked", {"step": step, "tool": name, "args": args,
                                                         "earlier_tx": label, "earlier_result": before})
                return f"BLOCKED: this exact {name} call already ran ({label}) and was not run again. Earlier result: {before}"
            self._log("guard", "tool_failed", {"step": step, "tool": name, "args": args,
                                               "status": out["status"], "error": out["error"]})
            return f"error: {out['error']}"
        try:
            value = tool.fn(**args)
            text = _canon(value)
        except Exception as exc:  # noqa: BLE001 - the model gets to see the error and try again
            reason = f"{type(exc).__name__}: {exc}"
            self._log("agent", "tool_failed", {"step": step, "tool": name, "args": args, "error": reason})
            return f"error: {reason}"
        self._log("agent", "tool_ran", {"step": step, "tool": name, "args": args, "result": value})
        return text
