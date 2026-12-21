import json
import tempfile
import unittest
from pathlib import Path

from crashproof_agent.demo import record_all, run_scenario, scenarios

ROOT = Path(__file__).resolve().parent.parent

# what each scripted run must do: status, answer or reason fragment, and the counters that matter
EXPECTED = {
    "everything": dict(status="done", text="refund limit is 200", model_calls=7, retries=1, repaired_replies=3,
                       compactions=2, blocked_duplicates=1, emails=1, unused=0),
    "messy-output": dict(status="done", text="Order 1042 shipped", model_calls=2, repaired_replies=2, emails=0, unused=0),
    "flaky-model": dict(status="done", text="5 business days", model_calls=4, retries=2, emails=0, unused=0),
    "double-send": dict(status="done", text="emailed once", model_calls=3, blocked_duplicates=1, emails=1, unused=0),
    "stuck-loop": dict(status="halted", text="loop detected", model_calls=3, emails=0, unused=5),
    "runaway-cost": dict(status="halted", text="model call budget of 5", model_calls=5, emails=0, unused=3),
    "long-history": dict(status="done", text="refund limit is 200", model_calls=4, compactions=2, emails=0, unused=0),
}


class TestScenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.data = record_all(cls._dir.name)
        cls.by_name = {s["name"]: s for s in cls.data["scenarios"]}

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def test_every_scenario_is_covered_here(self):
        self.assertEqual(set(self.by_name), set(EXPECTED) | {"cache-guard"})

    def test_each_scenario_does_what_it_says(self):
        for name, want in EXPECTED.items():
            with self.subTest(scenario=name):
                record = self.by_name[name]
                result = record["runs"][-1]["result"]
                self.assertEqual(result["status"], want["status"])
                self.assertIn(want["text"], result["answer"] or result["reason"])
                for key in ("model_calls", "retries", "repaired_replies", "compactions", "blocked_duplicates"):
                    if key in want:
                        self.assertEqual(result[key], want[key], key)
                self.assertEqual(len(record["emails_sent"]), want["emails"])
                self.assertEqual(record["unused_replies"], want["unused"])

    def test_the_cache_scenario_reuses_one_answer_and_refuses_the_other(self):
        record = self.by_name["cache-guard"]
        first, reworded, other = (r["result"] for r in record["runs"])
        self.assertEqual((first["model_calls"], first["cache_hits"]), (2, 0))
        self.assertEqual((reworded["model_calls"], reworded["cache_hits"]), (0, 2))
        self.assertEqual(reworded["answer"], first["answer"])
        self.assertEqual((other["model_calls"], other["cache_hits"]), (2, 0))
        self.assertIn("1043", other["answer"])
        self.assertIn("cache_refused", [e["action"] for e in record["entries"]])
        self.assertEqual(record["unused_replies"], 0)

    def test_every_ledger_verifies(self):
        for record in self.data["scenarios"]:
            with self.subTest(scenario=record["name"]):
                self.assertTrue(record["ledger"]["ok"])
                self.assertEqual(record["ledger"]["entries"], len(record["entries"]))

    def test_the_double_send_really_sends_one_email(self):
        record = self.by_name["double-send"]
        self.assertEqual(record["emails_sent"], [{"to": "ana@example.com", "subject": "Order 1042"}])

    def test_the_stuck_loop_stops_long_before_the_budget(self):
        result = self.by_name["stuck-loop"]["runs"][0]["result"]
        self.assertTrue(result["findings"])
        self.assertLess(result["model_calls"], 20)

    def test_the_compaction_scenario_reports_the_fact_it_kept(self):
        entries = [e for e in self.by_name["long-history"]["entries"] if e["action"] == "compacted"]
        self.assertTrue(entries)
        for e in entries:
            self.assertLess(e["data"]["after_tokens"], e["data"]["before_tokens"])
            self.assertTrue(e["data"]["fits"])
            self.assertIn("refund limit", e["data"]["facts"]["kept"])

    def test_runs_are_identical_every_time(self):
        with tempfile.TemporaryDirectory() as other:
            again = record_all(other)
        self.assertEqual(json.dumps(self.data, sort_keys=True), json.dumps(again, sort_keys=True))

    def test_the_page_data_is_the_real_output(self):
        """docs/runs.json is what the browser page replays. It must be exactly what the code produces."""
        saved = json.loads((ROOT / "docs" / "runs.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, self.data, "docs/runs.json is stale: run `python scripts/record_runs.py`")

    def test_a_single_scenario_can_be_rerun_into_a_given_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.jsonl"
            record = run_scenario(scenarios()[1], path)
            self.assertTrue(path.exists())
            self.assertEqual(record["name"], "messy-output")


if __name__ == "__main__":
    unittest.main()
