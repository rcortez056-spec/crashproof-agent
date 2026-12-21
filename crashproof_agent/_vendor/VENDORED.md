# Vendored code

These four packages are copied here **unchanged**, so crashproof-agent has no dependencies and
runs from a plain checkout. `MANIFEST.sha256` holds the hash of every file, and the test suite
fails if one is edited.

| Folder | Source repository | Commit | What it does here |
|---|---|---|---|
| `json_repair/` | rcortez056-spec/json-repair | `2558f1f` | repairs the model's JSON and lists every fix |
| `context_compactor/` | rcortez056-spec/context-compactor | `b506844` | shrinks the history to a token budget |
| `similar_prompt_cache/` | rcortez056-spec/similar-prompt-cache | `71b9c23` | reuses answers, refuses wrong matches |
| `guarded_agent_runner/` | rcortez056-spec/guarded-agent-runner | `309df1c` | duplicate guard, loop watchdog, tamper-evident ledger |

The loop watchdog is the one from `handoff-watchdog` (commit `8165aa3`). `guarded-agent-runner`
already carries an unchanged copy of it as `watchdog.py`, with one comment line added at the top,
so it is not copied a second time.

All five are MIT licensed, as is this repository.
