"""Write or check the SHA-256 of every vendored file.

    python scripts/vendor_manifest.py --write    after copying new code in
    python scripts/vendor_manifest.py --check    exit 1 if a vendored file was edited
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "crashproof_agent" / "_vendor"
MANIFEST = ROOT / "MANIFEST.sha256"


def current() -> list[str]:
    lines = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}")
    return lines


def main(argv) -> int:
    if argv[1:] == ["--write"]:
        MANIFEST.write_text("\n".join(current()) + "\n", encoding="utf-8")
        print(f"wrote {len(current())} entries")
        return 0
    if argv[1:] == ["--check"]:
        want = MANIFEST.read_text(encoding="utf-8").splitlines()
        have = current()
        if want == have:
            print(f"ok: {len(have)} vendored files unchanged")
            return 0
        for line in sorted(set(want) ^ set(have)):
            print("differs:", line)
        return 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
