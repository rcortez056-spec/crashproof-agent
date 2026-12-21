"""Command line: context-compactor compact chat.json --budget 2000"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .core import CompactError, compact, total_tokens


def _load(path):
    try:
        text = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
    except OSError as exc:
        raise CompactError("cannot read %s: %s" % (path, exc.strerror or exc))
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CompactError("%s is not valid JSON: %s" % (path, exc))
    if isinstance(data, dict) and isinstance(data.get("messages"), list):
        data = data["messages"]
    if not isinstance(data, list):
        raise CompactError("expected a JSON list of messages, or an object with a \"messages\" list")
    return data


def _n(value):
    return "{:,}".format(value)


def format_report(report):
    lines = ["context-compactor"]
    lines.append("  before: %s tokens (%d messages)   budget: %s" % (
        _n(report["before_tokens"]), report["before_messages"], _n(report["budget"])))
    lines.append("  after:  %s tokens (%d messages)   fits: %s" % (
        _n(report["after_tokens"]), report["after_messages"], "yes" if report["fits"] else "NO"))
    if report["steps"]:
        lines.append("  steps:")
        labels = {
            "dedupe": "dropped %d duplicate messages",
            "truncate": "cut %d long tool outputs",
            "summarize": "replaced %d old messages with one summary",
        }
        for s in report["steps"]:
            lines.append("    %-10s %s (%s tokens)" % (
                s["name"], labels[s["name"]] % s["messages"], "-" + _n(s["saved_tokens"])))
    else:
        lines.append("  steps: none needed")
    p = report["protected"]
    lines.append("  protected: %d system, %d recent, %d pinned" % (p["system"], p["recent"], p["pinned"]))
    f = report["facts"]
    if f["kept"] or f["lost"]:
        total = len(f["kept"]) + len(f["lost"])
        lines.append("  facts: kept %d of %d" % (len(f["kept"]), total))
        for fact in f["lost"]:
            lines.append("    LOST: %s" % fact)
    if not report["fits"]:
        lines.append("  note: the protected messages alone are over the budget")
    return "\n".join(lines)


def _build_parser():
    p = argparse.ArgumentParser(
        prog="context-compactor",
        description="Shrink a chat history to fit a token budget.",
    )
    p.add_argument("--version", action="version", version="context-compactor " + __version__)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compact", help="compact a chat history")
    c.add_argument("file", help="chat JSON file, or - for stdin")
    c.add_argument("--budget", type=int, required=True, help="token budget for the whole history")
    c.add_argument("--keep-last", type=int, default=4, help="always keep the last N messages (default 4)")
    c.add_argument("--pin", action="append", default=[], metavar="REGEX",
                   help="never compact messages matching this pattern (repeatable)")
    c.add_argument("--check", action="append", default=[], metavar="TEXT",
                   help="a fact that must survive; exit 1 if it is lost (repeatable)")
    c.add_argument("--max-tool-chars", type=int, default=600,
                   help="tool outputs longer than this are cut (default 600)")
    c.add_argument("--summary-role", default="system", help="role for the summary message (default system)")
    c.add_argument("--out", help="write the compacted messages here as JSON")
    c.add_argument("--format", choices=("text", "json"), default="text", help="what to print (default text)")

    t = sub.add_parser("tokens", help="estimate the token count of a chat history")
    t.add_argument("file", help="chat JSON file, or - for stdin")
    return p


def main(argv=None):
    args = _build_parser().parse_args(argv)
    try:
        messages = _load(args.file)
        if args.command == "tokens":
            compact(messages, 1)  # validates the shape
            print(total_tokens(messages))
            return 0
        result = compact(
            messages,
            args.budget,
            keep_last=args.keep_last,
            pins=args.pin,
            max_tool_chars=args.max_tool_chars,
            summary_role=args.summary_role,
            checks=args.check,
        )
    except CompactError as exc:
        print("context-compactor: %s" % exc, file=sys.stderr)
        return 2
    report = result["report"]
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(result["messages"], fh, indent=2, ensure_ascii=False)
                fh.write("\n")
        except OSError as exc:
            print("context-compactor: cannot write %s: %s" % (args.out, exc.strerror or exc), file=sys.stderr)
            return 2
    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_report(report))
    return 0 if report["fits"] and not report["facts"]["lost"] else 1
