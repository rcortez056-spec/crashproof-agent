"""Command line: repair a file or stdin, and report every change."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from . import __version__
from .core import repair


def _read(path: str) -> str:
    try:
        if path == "-":
            return sys.stdin.read()
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError as exc:
        raise ValueError("cannot read %s: %s" % (path, exc.strerror or exc)) from None
    except UnicodeDecodeError:
        raise ValueError("%s is not valid UTF-8 text" % path) from None


def _summary(fixes) -> str:
    counts = Counter(f.kind for f in fixes)
    return ", ".join("%s x%d" % (k, v) if v > 1 else k for k, v in counts.items())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="json-repair", description=__doc__)
    parser.add_argument("--version", action="version", version="json-repair %s" % __version__)
    parser.add_argument("file", nargs="?", default="-", help="file to repair, or - for stdin (default)")
    parser.add_argument("--indent", type=int, default=2, help="spaces per level (default 2)")
    parser.add_argument("--compact", action="store_true", help="write one line with no spaces")
    parser.add_argument("--report", action="store_true", help="list every fix with its line and column")
    parser.add_argument("--json", action="store_true", help="write a JSON object with text, fixes and ok")
    parser.add_argument("--check", action="store_true",
                        help="write nothing; exit 0 if already valid, 1 if it needed repair, 2 if it cannot be repaired")
    args = parser.parse_args(argv)
    if args.indent < 0:
        parser.error("--indent must be 0 or more")
    try:
        text = _read(args.file)
    except ValueError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    result = repair(text, None if args.compact else args.indent)

    if args.json:
        print(json.dumps({
            "ok": result.ok, "error": result.error, "text": result.text,
            "fixes": [{"kind": f.kind, "line": f.line, "col": f.col, "detail": f.detail} for f in result.fixes],
        }))
    elif not args.check and result.ok:
        print(result.text)
    if not result.ok:
        print("error: %s" % result.error, file=sys.stderr)
        return 2
    if args.check:
        if result.fixes:
            print("needs repair: %s" % _summary(result.fixes), file=sys.stderr)
            return 1
        return 0
    if args.report:
        for f in result.fixes:
            print("line %d, col %d  %-22s %s" % (f.line, f.col, f.kind, f.detail), file=sys.stderr)
    if result.fixes:
        print("repaired: %d fix%s (%s)" % (len(result.fixes), "" if len(result.fixes) == 1 else "es", _summary(result.fixes)),
              file=sys.stderr)
    else:
        print("already valid JSON, nothing changed", file=sys.stderr)
    return 0
