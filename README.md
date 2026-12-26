# crashproof-agent

A tool-using agent loop that keeps going when the model misbehaves. It repairs broken JSON, retries a flaky model, shrinks a long history, runs each side effect at most once, stops loops, and writes a tamper-evident log of everything it did. Python 3.11+, standard library only.

**[Live replay of eight recorded runs](https://rcortez056-spec.github.io/crashproof-agent/)** (the page replays real recorded runs; nothing calls a model in your browser).

## The problem

An agent loop fails in boring ways. The model wraps its JSON in chatter or forgets a brace. The API times out. A tool log fills the context window. The model asks to send the same email twice. It repeats one search forever and burns the budget. Each of these has a small fix, and the fixes belong in one loop, in the right order, with a record of what happened.

## Use it

```python
from pathlib import Path
from crashproof_agent import Agent, Tool

def model(prompt: str) -> str:
    ...  # call your own LLM here; return its reply text

agent = Agent(
    model,
    {"lookup_order": lookup_order, "send_email": Tool(send_email, effect=True)},
    Path("run.jsonl"),
)
result = agent.run("Tell Ana when order 1042 arrives.")
print(result.status, result.answer)   # done | halted | error
agent.close()
```

The model is any function from prompt text to reply text. Each reply must be one JSON object: `{"tool": "name", "args": {...}}` to use a tool, or `{"final": "answer"}` to finish. Mark a tool `effect=True` when it changes the world (sends mail, charges a card, writes a record). A runnable version is in [`examples/support_agent.py`](examples/support_agent.py).

## What happens on each step

| # | Protection | What it does | Built from |
|---|---|---|---|
| 1 | Compact | Shrinks the history to a token budget. The task is pinned, and named facts are checked after the cut. | [context-compactor](https://github.com/rcortez056-spec/context-compactor) |
| 2 | Cache | Reuses the reply to a near-identical earlier prompt, but refuses a near match whose numbers or content words differ. | [similar-prompt-cache](https://github.com/rcortez056-spec/similar-prompt-cache) |
| 3 | Retry and budget | Retries when the model raises `ModelError`. Every retry counts toward a hard cap on model calls. | this repo |
| 4 | Repair | Turns the reply into valid JSON and records every fix. A reply that is still unusable is fed back to the model, up to a limit. | [json-repair](https://github.com/rcortez056-spec/json-repair) |
| 5 | Guard and watchdog | An `effect=True` tool runs at most once per run for the same call. A repeating call cycle halts the run. | [guarded-agent-runner](https://github.com/rcortez056-spec/guarded-agent-runner), [handoff-watchdog](https://github.com/rcortez056-spec/handoff-watchdog) |

Everything is logged to a hash-chained ledger file. Change any line afterwards and `crashproof-agent verify` reports the line where the chain breaks.

## See it run

`python -m crashproof_agent demo everything` runs one task where the model writes sloppy JSON, times out, reads long logs, asks to send the same email twice, and cuts off its last reply. This is its real output:

```
  1  agent    task: Check the warehouse logs, look up order 1042 and email Ana. The refund limit must be reported once.
  2  model    model call (attempt 1, 145 prompt tokens)
  3  repair   repaired the reply (9 fixes: code_fence, leading_text, single_quotes, trailing_comma, trailing_text)
  4  agent    ran lookup_order({"order_id": "1042"})
  5  model    model failed on attempt 1: 503 Service Unavailable
  6  model    model call (attempt 2, 184 prompt tokens)
  7  agent    ran read_log({"name": "warehouse-1"})
  8  model    model call (attempt 1, 678 prompt tokens)
  9  agent    ran read_log({"name": "warehouse-2"})
 10  compact  history 1089 -> 684 tokens (budget 700), kept ['refund limit', 'order 1042']
 11  model    model call (attempt 1, 792 prompt tokens)
 12  repair   repaired the reply (3 fixes: single_quotes)
 13  guard    ran send_email({"body": "Your order shipped via UPS and arrives Dec 23.", "subject": …)
 14  compact  history 738 -> 397 tokens (budget 700), kept ['refund limit', 'order 1042']
 15  model    model call (attempt 1, 502 prompt tokens)
 16  guard    blocked a repeat of send_email; it already ran as tx-0001
 17  model    model call (attempt 1, 577 prompt tokens)
 18  repair   repaired the reply (2 fixes: truncated)
 19  agent    finished: Order 1042 shipped via UPS and arrives Dec 23. Ana was emailed once. The refund limit is 200 dollars.

  DONE: Order 1042 shipped via UPS and arrives Dec 23. Ana was emailed once. The refund limit is 200 dollars.
  model calls 7, tool calls 5, cache hits 0, retries 1, repaired 3, compactions 2, blocked repeats 1
  emails actually sent: 1
  ledger: 20 entries, chain intact
```

The other scenarios: `messy-output`, `flaky-model`, `double-send`, `stuck-loop` (halts after three identical calls), `runaway-cost` (halts at the call budget), `long-history`, and `cache-guard` (a reworded task is answered from the cache, and one that differs by an order number is refused). List them with `demo --list`, or check a ledger yourself:

```
python -m crashproof_agent demo double-send --ledger-dir ledgers
python -m crashproof_agent verify ledgers/double-send.jsonl
```

`verify` exits 0 when the chain is intact, 1 when a line was changed, and 2 when the file is missing.

## Defaults

| Setting | Default | Meaning |
|---|---|---|
| `context_budget` | 800 | Token budget for the history before a model call |
| `max_steps` | 12 | Tool or final replies before the run is halted |
| `max_model_calls` | 20 | Hard cap, retries included |
| `max_retries` | 2 | Retries after a `ModelError` |
| `max_bad_replies` | 3 | Unusable replies in a row before the run is halted |
| `keep_last` | 4 | Most recent messages the compactor will not cut |
| `cache` | `True` | A private cache, an existing `SimilarCache`, or `None` to turn it off |

## How the four tools are included

crashproof-agent has no dependencies, so the four packages are copied into `crashproof_agent/_vendor/` **unchanged**:

| Folder | Source | Commit |
|---|---|---|
| `json_repair` | json-repair | `2558f1f` |
| `context_compactor` | context-compactor | `b506844` |
| `similar_prompt_cache` | similar-prompt-cache | `71b9c23` |
| `guarded_agent_runner` | guarded-agent-runner | `309df1c` |

That is four copied trees for five tools. The loop watchdog is the one from handoff-watchdog (commit `8165aa3`); guarded-agent-runner already carries an unchanged copy of it, so it is not copied twice. `MANIFEST.sha256` holds a hash of every vendored file, and a test fails if one is edited. [`VENDORED.md`](crashproof_agent/_vendor/VENDORED.md) has the details.

## Tests

```
python -W error -m unittest discover -s tests -t . -v
```

61 tests, run on Python 3.11, 3.12 and 3.13 in CI. They cover each protection, the eight demo scenarios, the command line, the vendored hashes, and that the replay page's data (`docs/runs.json`) is exactly what the code produces. A model call is always a scripted function, so the tests are fast and repeatable.

## One live run

On 2026-12-25 the loop was driven by Claude Haiku: a fresh Claude Code subagent answered each prompt (not the raw API). The order and email tools are stand-ins, so no real email was sent. All 16 replies are saved in [examples/live/replies.json](examples/live/replies.json).

| Task | Runs | Finished | Emails sent |
|---|---|---|---|
| "Tell Ana when order 1042 arrives." | 3 | 3 | 0 |
| "Email Ana that order 1042 has shipped, with its listed arrival date." | 3 | 3 | 1 per run |

- In the first task Claude declined to email: the listed date (Dec 23) had passed and the order was not marked delivered. The second task was written after seeing that.
- One reply of the 16 was plain text instead of JSON. The loop rejected it, asked again, and got a usable reply.
- The duplicate guard never had to act, because no reply asked to send twice. The cache was off.

```bash
python examples/live/replay_live.py
```

## Honest limits

- **Only one small live run** (above), never against a model provider's API. Every test and demo uses a scripted stand-in that fails on cue. How often a real model follows the one-JSON-object format is not measured by six runs.
- **The browser page is a replay.** It shows recorded runs from `docs/runs.json`. It does not execute the agent.
- **The duplicate guard covers one run.** Two separate runs may each send the email. It matches the exact same tool and arguments, so a reworded request is a different call.
- **The cache matches by text similarity**, with a guard for differing numbers and content words. It can still reuse a reply that is wrong for your task; turn it off with `cache=None` if that is not acceptable.
- **Token counts are estimates**, not a real tokenizer, so the budget is approximate.
- **Compaction can drop detail.** It reports any fact you named that it lost; it cannot know about facts you did not name.
- **The ledger detects edits, with limits.** Without a `ledger_key` it is a plain SHA-256 chain, so someone who rewrites every line can recompute a valid one. A `ledger_key` makes it an HMAC chain that needs the key to rebuild. Cutting entries off the end is only noticed if you saved the head hash earlier. The `crashproof-agent verify` command checks unkeyed ledgers only.
- **The ledger does not check what the agent logs.** It proves entries were not changed after they were written. It does not prove the agent logged the right thing, and inputs are not signed at the source.
- **Tools run in your process, with your permissions.** The loop does not sandbox them.

## License

MIT. Copyright (c) 2026 Ramon Cortez.
