"""Command line: score two prompts, or measure a threshold on labelled pairs."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .core import compare


def _score(args) -> int:
    score, guard_ok = compare(args.a, args.b)
    verdict = "HIT" if score >= args.threshold and guard_ok else "MISS"
    reason = ""
    if not guard_ok:
        reason = " (numbers, quoted text, negations or content words differ)"
    elif score < args.threshold:
        reason = " (not similar enough)"
    if args.json:
        print(json.dumps({"score": score, "guard_ok": guard_ok, "threshold": args.threshold, "verdict": verdict}))
    else:
        print(f"similarity {score:.3f}  guard {'ok' if guard_ok else 'differs'}  threshold {args.threshold}  -> {verdict}{reason}")
    return 0 if verdict == "HIT" else 1


def load_pairs(path: str) -> list[dict]:
    try:
        if path == "-":
            text = sys.stdin.read()
        else:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc.strerror or exc}") from None
    pairs = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not (isinstance(row["a"], str) and isinstance(row["b"], str) and isinstance(row["same"], bool)):
                raise TypeError("a and b must be text and same must be true or false")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}: line {number}: {exc}") from None
        pairs.append(row)
    if not pairs:
        raise ValueError(f"{path}: no pairs found")
    return pairs


def evaluate(pairs: list[dict], thresholds: list[float]) -> list[dict]:
    scored = [(compare(p["a"], p["b"]), p["same"]) for p in pairs]
    same = sum(1 for _, s in scored if s)
    different = len(scored) - same
    rows = []
    for t in thresholds:
        hit = [((score >= t) and guard, s) for (score, guard), s in scored]
        rows.append({
            "threshold": t,
            "right_hits": sum(1 for h, s in hit if h and s),
            "same_pairs": same,
            "wrong_hits": sum(1 for h, s in hit if h and not s),
            "different_pairs": different,
        })
    return rows


def _eval(args) -> int:
    pairs = load_pairs(args.pairs)
    thresholds = args.threshold or [0.6, 0.7, 0.8, 0.9]
    rows = evaluate(pairs, thresholds)
    if args.json:
        print(json.dumps(rows))
    else:
        print(f"{len(pairs)} pairs  (a wrong hit is the costly one: it serves an answer to a different question)")
        print("threshold  right hits      wrong hits")
        for r in rows:
            print(f"{r['threshold']:<10} {r['right_hits']:>3} of {r['same_pairs']:<7}  {r['wrong_hits']:>3} of {r['different_pairs']}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="similar-prompt-cache", description=__doc__)
    parser.add_argument("--version", action="version", version=f"similar-prompt-cache {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    score = sub.add_parser("score", help="compare two prompts (exit 0 hit, 1 miss)")
    score.add_argument("a")
    score.add_argument("b")
    score.add_argument("--threshold", type=float, default=0.7)
    score.add_argument("--json", action="store_true")

    ev = sub.add_parser("eval", help="count right and wrong hits on labelled pairs (JSONL: a, b, same)")
    ev.add_argument("pairs", help="JSONL file, or - for stdin")
    ev.add_argument("--threshold", type=float, action="append", help="repeat to try several; default 0.6 to 0.9")
    ev.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    try:
        return _score(args) if args.command == "score" else _eval(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
