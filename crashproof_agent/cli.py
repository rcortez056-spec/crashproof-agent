"""Command line: run the scripted demos, or check a ledger file."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from ._vendor.guarded_agent_runner import verify_file
from .demo import record_all, run_scenario, scenarios

_TAGS = {
    "repair": "repair", "cache": "cache", "compactor": "compact", "guard": "guard",
    "watchdog": "watchdog", "model": "model",
}


def _line(entry: dict) -> str:
    data = dict(entry["data"])
    data.pop("run", None)
    action = entry["action"]
    tag = _TAGS.get(entry["agent"], "agent")
    if action == "reply_repaired":
        kinds = ", ".join(sorted({f["kind"] for f in data["fixes"]}))
        text = f"repaired the reply ({len(data['fixes'])} fixes: {kinds})"
    elif action == "reply_rejected":
        text = f"rejected the reply: {data['reason']}"
    elif action == "model_error":
        text = f"model failed on attempt {data['attempt']}: {data['error']}"
    elif action == "model_call":
        text = f"model call (attempt {data['attempt']}, {data['prompt_tokens']} prompt tokens)"
    elif action == "cache_hit":
        text = f"cache hit (similarity {data['score']:.2f}), no model call"
    elif action == "cache_refused":
        text = "cache refused a near match: " + data["note"]
    elif action == "compacted":
        text = f"history {data['before_tokens']} -> {data['after_tokens']} tokens (budget {data['budget']}), kept {data['facts']['kept']}"
    elif action == "tool_ran":
        args = json.dumps(data["args"])
        text = f"ran {data['tool']}({args if len(args) <= 60 else args[:59] + '…'})"
    elif action == "tool_failed":
        text = f"{data['tool']} failed: {data['error']}"
    elif action == "duplicate_blocked":
        text = f"blocked a repeat of {data['tool']}; it already ran as {data['earlier_tx']}"
    elif action == "loop_halt":
        text = "stopped a loop: " + "; ".join(f["detail"] for f in data["findings"])[:110]
    elif action == "stopped":
        text = f"stopped ({data['status']}): {data['reason']}"
    elif action == "done":
        text = "finished: " + data["answer"]
    elif action == "run_started":
        text = "task: " + data["task"]
    elif action == "run_finished":
        return ""
    else:
        text = json.dumps(data)[:100]
    return f"{entry['seq']:>3}  {tag:<8} {text}"


def _show(record: dict) -> None:
    print(f"\n{record['title']}\n  {record['blurb']}\n")
    for entry in record["entries"]:
        line = _line(entry)
        if line:
            print(line)
    for run in record["runs"]:
        r = run["result"]
        print(f"\n  {r['status'].upper()}: {r['answer'] or r['reason']}")
        print("  model calls {model_calls}, tool calls {tool_calls}, cache hits {cache_hits}, retries {retries}, "
              "repaired {repaired_replies}, compactions {compactions}, blocked repeats {blocked_duplicates}".format(**r))
    if record["emails_sent"]:
        print(f"  emails actually sent: {len(record['emails_sent'])}")
    ledger = record["ledger"]
    print(f"  ledger: {ledger['entries']} entries, chain {'intact' if ledger['ok'] else 'BROKEN'}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="crashproof-agent", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="run scripted failure scenarios (no model, no network)")
    demo.add_argument("name", nargs="?", help="one scenario; leave out to run them all")
    demo.add_argument("--list", action="store_true", help="list the scenarios and exit")
    demo.add_argument("--json", action="store_true", help="print the full records as JSON")
    demo.add_argument("--ledger-dir", help="keep the ledger files here (default: a temporary folder)")
    check = sub.add_parser("verify", help="check a ledger file from the first line to the last")
    check.add_argument("ledger")
    args = parser.parse_args(argv)

    if args.command == "verify":
        path = Path(args.ledger)
        if not path.is_file():
            print(f"crashproof-agent: no such file: {path}", file=sys.stderr)
            return 2
        result = verify_file(path)
        if result.ok:
            print(f"ok: {result.entries} entries, head {result.head[:16]}")
            return 0
        print(f"BROKEN at line {result.problem.line}: {result.problem.message}", file=sys.stderr)
        return 1

    chosen = scenarios()
    if args.list:
        for s in chosen:
            print(f"{s.name:<14} {s.title}")
        return 0
    if args.name:
        chosen = [s for s in chosen if s.name == args.name]
        if not chosen:
            names = ", ".join(s.name for s in scenarios())
            print(f"crashproof-agent: no scenario '{args.name}'. Choose from: {names}", file=sys.stderr)
            return 2
    folder = Path(args.ledger_dir) if args.ledger_dir else Path(tempfile.mkdtemp(prefix="crashproof-"))
    folder.mkdir(parents=True, exist_ok=True)
    records = [run_scenario(s, folder / f"{s.name}.jsonl") for s in chosen]
    if args.json:
        print(json.dumps({"version": 1, "scenarios": records}, indent=2, ensure_ascii=False))
    else:
        for record in records:
            _show(record)
        print(f"\nledgers: {folder}")
    return 0 if all(r["ledger"]["ok"] for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
