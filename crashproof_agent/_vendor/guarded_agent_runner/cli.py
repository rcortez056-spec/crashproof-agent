"""Command line: guarded-agent-runner demo | verify | show."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

from . import __version__
from .demo import make_runner
from .ledger import verify_file

LABELS = {"handoff_loop": "LOOP", "repeated_message": "REPEAT", "deadlock": "DEADLOCK"}


def _key_from_env(name: str | None) -> bytes | None:
    if not name:
        return None
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"environment variable {name} is not set")
    return value.encode("utf-8")


def _summary(entry: dict) -> str:
    data, action = entry["data"], entry["action"]
    if action == "handoff":
        return f"-> {data.get('to')}: {data.get('message', '')}"
    if action == "action":
        return f"{data.get('action')} key={data.get('key')} {data.get('status')}"
    if action == "halt":
        found = data.get("findings")
        if found:
            return "; ".join(f"{LABELS.get(f['kind'], f['kind'])} {f['detail']}" for f in found)
        return str(data.get("reason", ""))
    if action == "run_started":
        return f"start at {data.get('start')}"
    if action == "run_finished":
        return f"{data.get('status')} after {data.get('turns')} turns"
    if action == "done":
        return f"result: {data.get('result')}"
    return json.dumps({k: v for k, v in data.items() if k != "task"}, sort_keys=True)


def _show_text(path: str) -> int:
    count = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            entry = json.loads(line)
            task = entry["data"].get("task", "")
            print(f"  {entry['seq']:>3}  {task:<10} {entry['agent']:<9} {entry['action']:<12} {_summary(entry)}")
            count += 1
    return count


def _outcome(actions: list[dict]) -> str:
    """The guard's verdict on the run's last action, in words."""
    if not actions:
        return "no action was taken"
    last = actions[-1]
    if last["status"] == "BLOCKED" and str(last["error"]).startswith("Duplicate"):
        return "BLOCKED (duplicate), nothing was sent twice"
    return last["status"]


def cmd_verify(args) -> int:
    try:
        key = _key_from_env(args.key_env)
        result = verify_file(args.ledger, key=key)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    elif result.ok:
        print(f"ok: {result.entries} entries, chain verified")
    else:
        p = result.problem
        where = f"line {p.line}" if p.line else "the file"
        print(f"PROBLEM: {p.kind} at {where}: {p.message}")
        print(f"  {result.entries} entries were good before it")
    return 0 if result.ok else 1


def cmd_show(args) -> int:
    try:
        print(f"guarded-agent-runner ledger: {args.ledger}")
        _show_text(args.ledger)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: cannot read {args.ledger}: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_demo(args) -> int:
    folder = tempfile.mkdtemp(prefix="guarded-agent-runner-")
    closers: list = []
    try:
        path = args.ledger or os.path.join(folder, "demo-ledger.jsonl")
        if args.ledger and os.path.exists(args.ledger):
            print(f"error: {args.ledger} already exists; choose a new file", file=sys.stderr)
            return 2
        runner = make_runner(path)
        closers.append(runner.close)
        print("guarded-agent-runner demo (stub agents and stub actions, nothing real is contacted)")
        print()

        first = runner.run("welcome-1", "planner", "Send Dana a welcome email.")
        print("1. A normal run")
        print(f"   {' -> '.join(first.route)}   {first.status} in {first.turns} turns")
        print(f"   send_email welcome-1042: {_outcome(first.actions)}")
        print()

        second = runner.run("welcome-2", "planner", "Send Dana a welcome email.")
        print("2. The same request again")
        print(f"   send_email welcome-1042: {_outcome(second.actions)}")
        print(f"   {' -> '.join(second.route)}   {second.status} in {second.turns} turns")
        print()

        third = runner.run("upload-1", "dev", "Add retry logic to the uploader.")
        print("3. Two agents bouncing work back and forth")
        print(f"   HALTED by the watchdog at turn {third.turns}")
        for f in third.findings:
            print(f"   {LABELS[f.kind]:<9} {f.detail}")
        print()

        good = verify_file(path)
        print("4. The ledger")
        print(f"   {good.entries} entries, chain verified: {'ok' if good.ok else 'FAILED'}")
        print()

        tampered = path + ".tampered"
        shutil.copyfile(path, tampered)
        with open(tampered, "rb") as handle:
            raw = handle.read()
        raw = raw.replace(b'"status":"SUCCESS"', b'"status":"BLOCKED"', 1)
        with open(tampered, "wb") as handle:
            handle.write(raw)
        bad = verify_file(tampered)
        print("5. Someone edits one entry (in a copy of the ledger)")
        if bad.problem is None:
            print("   verify: no problem found (unexpected)")
            return 1
        print(f"   verify: {bad.problem.kind} at line {bad.problem.line}: {bad.problem.message}")
        os.remove(tampered)
        return 0 if good.ok and bad.problem else 1
    finally:
        for close in closers:
            close()
        shutil.rmtree(folder, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="guarded-agent-runner",
        description="Run agents through a duplicate guard, a loop watchdog and a tamper-evident ledger.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the built-in demo")
    demo.add_argument("--ledger", metavar="FILE", help="keep the demo ledger in this new file")
    demo.set_defaults(func=cmd_demo)

    verify = sub.add_parser("verify", help="check a ledger file; exit 0 ok, 1 problem, 2 unreadable")
    verify.add_argument("ledger")
    verify.add_argument("--key-env", metavar="NAME", help="environment variable holding the secret key")
    verify.add_argument("--json", action="store_true", help="print the result as JSON")
    verify.set_defaults(func=cmd_verify)

    show = sub.add_parser("show", help="print a ledger file as a readable table")
    show.add_argument("ledger")
    show.set_defaults(func=cmd_show)

    args = parser.parse_args(argv)
    return args.func(args)
