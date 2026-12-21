"""Re-record docs/runs.json from the code. The browser page replays this file."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from crashproof_agent.demo import record_all  # noqa: E402

with tempfile.TemporaryDirectory() as folder:
    data = record_all(folder)
out = ROOT / "docs" / "runs.json"
out.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
print(f"wrote {out.relative_to(ROOT)}: {len(data['scenarios'])} scenarios")
