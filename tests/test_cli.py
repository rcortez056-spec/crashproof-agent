import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from crashproof_agent.cli import main

ROOT = Path(__file__).resolve().parent.parent


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def test_list_shows_every_scenario(self):
        code, out, _ = run("demo", "--list")
        self.assertEqual(code, 0)
        for name in ("everything", "messy-output", "flaky-model", "double-send", "stuck-loop",
                     "runaway-cost", "long-history", "cache-guard"):
            self.assertIn(name, out)

    def test_one_scenario_prints_its_story_and_a_verified_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            code, out, _ = run("demo", "double-send", "--ledger-dir", d)
            self.assertEqual(code, 0)
            self.assertIn("blocked a repeat of send_email", out)
            self.assertIn("emails actually sent: 1", out)
            self.assertIn("chain intact", out)
            self.assertTrue((Path(d) / "double-send.jsonl").exists())

    def test_json_output_is_parseable(self):
        code, out, _ = run("demo", "stuck-loop", "--json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["scenarios"][0]["runs"][0]["result"]["status"], "halted")

    def test_an_unknown_scenario_is_an_error(self):
        code, _, err = run("demo", "nope")
        self.assertEqual(code, 2)
        self.assertIn("no scenario 'nope'", err)

    def test_verify_accepts_a_good_ledger_and_rejects_an_edited_one(self):
        with tempfile.TemporaryDirectory() as d:
            run("demo", "messy-output", "--ledger-dir", d)
            path = Path(d) / "messy-output.jsonl"
            code, out, _ = run("verify", str(path))
            self.assertEqual(code, 0)
            self.assertIn("ok: 8 entries", out)
            path.write_text(path.read_text().replace("lookup_order", "drop_database", 1))
            code, _, err = run("verify", str(path))
            self.assertEqual(code, 1)
            self.assertIn("BROKEN at line", err)

    def test_verify_reports_a_missing_file(self):
        code, _, err = run("verify", "/no/such/ledger.jsonl")
        self.assertEqual(code, 2)
        self.assertIn("no such file", err)

    def test_the_example_runs(self):
        done = subprocess.run([sys.executable, str(ROOT / "examples" / "support_agent.py")],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("emails sent: 1", done.stdout)
        self.assertIn("blocked repeats: 1", done.stdout)

    def test_it_runs_as_a_module(self):
        done = subprocess.run([sys.executable, "-m", "crashproof_agent", "demo", "--list"],
                              cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("everything", done.stdout)


if __name__ == "__main__":
    unittest.main()
