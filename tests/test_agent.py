import json
import tempfile
import unittest
from pathlib import Path

from crashproof_agent import Agent, ModelError, Tool
from crashproof_agent._vendor.guarded_agent_runner import verify_file
from crashproof_agent._vendor.similar_prompt_cache import SimilarCache

from .helpers import OPEN, Script, actions, call, final, make


class Base(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.tmp = self._dir.name
        self.addCleanup(self._dir.cleanup)
        self.addCleanup(self._close_agents)

    @staticmethod
    def _close_agents():
        while OPEN:
            OPEN.pop().close()


class TestRepair(Base):
    def test_a_messy_reply_is_repaired_and_the_fixes_are_recorded(self):
        messy = "Sure!\n```json\n{'tool': 'echo', 'args': {'text': 'hi',}}\n```"
        agent, script, path = make(self.tmp, [messy, final("done")])
        result = agent.run("say hi")
        self.assertEqual((result.status, result.answer), ("done", "done"))
        self.assertEqual(result.repaired_replies, 1)
        self.assertEqual(result.tool_calls, 1)
        self.assertIn("reply_repaired", actions(path))
        entry = next(json.loads(l) for l in path.read_text().splitlines() if '"reply_repaired"' in l)
        kinds = {f["kind"] for f in entry["data"]["fixes"]}
        self.assertTrue({"code_fence", "single_quotes", "trailing_comma"} <= kinds)
        self.assertEqual(entry["data"]["before"], messy)

    def test_a_clean_reply_is_not_reported_as_repaired(self):
        agent, _, path = make(self.tmp, [final("ok")])
        self.assertEqual(agent.run("t").repaired_replies, 0)
        self.assertNotIn("reply_repaired", actions(path))

    def test_a_cut_off_reply_is_repaired(self):
        agent, _, _ = make(self.tmp, ['{"final": "all good"'])
        result = agent.run("t")
        self.assertEqual((result.status, result.answer, result.repaired_replies), ("done", "all good", 1))

    def test_unusable_replies_are_fed_back_and_the_model_recovers(self):
        agent, script, _ = make(self.tmp, ["I cannot help with that", "[1, 2]", final("ok")])
        result = agent.run("t")
        self.assertEqual((result.status, result.rejected_replies), ("done", 2))
        self.assertIn("not usable", script.prompts[1])
        self.assertIn("no usable JSON", script.prompts[1])

    def test_replies_with_the_wrong_shape_are_rejected(self):
        for bad, text in [(json.dumps({"tool": "echo", "final": "x"}), "both"),
                          (json.dumps({"hello": 1}), "needs a 'tool' or a 'final'"),
                          (json.dumps({"final": ""}), "non-empty"),
                          (json.dumps({"tool": "echo", "args": [1]}), "'args' an object")]:
            with self.subTest(bad=bad):
                agent, script, _ = make(self.tmp, [bad, final("ok")])
                result = agent.run("t")
                self.assertEqual(result.rejected_replies, 1)
                self.assertIn(text, script.prompts[1])

    def test_a_reply_that_is_not_text_is_rejected(self):
        agent, _, _ = make(self.tmp, [None, final("ok")])
        result = agent.run("t")
        self.assertEqual((result.status, result.rejected_replies), ("done", 1))

    def test_too_many_unusable_replies_in_a_row_stop_the_run(self):
        agent, _, _ = make(self.tmp, ["nope"] * 5, max_bad_replies=3)
        result = agent.run("t")
        self.assertEqual(result.status, "halted")
        self.assertIn("3 unusable replies in a row", result.reason)
        self.assertEqual(result.model_calls, 3)

    def test_the_bad_reply_count_resets_after_a_good_one(self):
        replies = ["x", "x", call("echo", text="a"), "x", "x", final("ok")]
        agent, _, _ = make(self.tmp, replies, max_bad_replies=3, cache=None)
        self.assertEqual(agent.run("t").status, "done")

    def test_an_unknown_tool_is_reported_to_the_model(self):
        agent, script, _ = make(self.tmp, [call("launch_missiles"), final("ok")])
        result = agent.run("t")
        self.assertEqual((result.status, result.tool_calls), ("done", 0))
        self.assertIn("unknown tool 'launch_missiles'", script.prompts[1])
        self.assertIn("echo", script.prompts[1])


class TestModelFailures(Base):
    def test_retries_then_succeeds(self):
        sleeps = []
        agent, _, _ = make(self.tmp, [ModelError("timeout"), ModelError("503"), final("ok")],
                           sleep=sleeps.append, retry_delay=0.5)
        result = agent.run("t")
        self.assertEqual((result.status, result.retries, result.model_calls), ("done", 2, 3))
        self.assertEqual(sleeps, [0.5, 1.0])

    def test_gives_up_after_the_retries_are_used(self):
        agent, script, _ = make(self.tmp, [ModelError("down")] * 5, max_retries=2)
        result = agent.run("t")
        self.assertEqual(result.status, "error")
        self.assertIn("failed 3 times in a row", result.reason)
        self.assertEqual(result.model_calls, 3)

    def test_other_exceptions_are_not_retried(self):
        def broken(prompt):
            raise KeyError("boom")
        agent = Agent(broken, {"echo": lambda text: text}, Path(self.tmp) / "l", sleep=lambda s: None)
        self.addCleanup(agent.close)
        result = agent.run("t")
        self.assertEqual(result.status, "error")
        self.assertIn("KeyError", result.reason)
        self.assertEqual(result.model_calls, 1)

    def test_every_retry_counts_against_the_call_budget(self):
        agent, _, _ = make(self.tmp, [ModelError("x")] * 10, max_model_calls=2, max_retries=5)
        result = agent.run("t")
        self.assertEqual(result.status, "halted")
        self.assertIn("budget of 2", result.reason)
        self.assertEqual(result.model_calls, 2)

    def test_the_call_budget_stops_a_run_that_never_finishes(self):
        replies = [call("echo", text=str(i)) for i in range(10)]
        agent, script, _ = make(self.tmp, replies, max_model_calls=4, max_steps=20, cache=None)
        result = agent.run("t")
        self.assertEqual((result.status, result.model_calls), ("halted", 4))
        self.assertEqual(len(script.prompts), 4)

    def test_the_step_limit_stops_a_run(self):
        replies = [call("echo", text=str(i)) for i in range(10)]
        agent, _, _ = make(self.tmp, replies, max_steps=3, cache=None)
        result = agent.run("t")
        self.assertEqual(result.status, "halted")
        self.assertIn("step limit of 3", result.reason)


class TestTools(Base):
    def test_a_side_effect_runs_once_however_often_it_is_asked(self):
        sent = []
        send = Tool(lambda to, body: sent.append(to) or {"sent": to}, effect=True)
        replies = [call("send", to="a", body="hi"),
                   json.dumps({"tool": "send", "args": {"body": "hi", "to": "a"}}),  # same call, other order
                   final("ok")]
        agent, script, path = make(self.tmp, replies, {"send": send}, cache=None)
        result = agent.run("t")
        self.assertEqual(sent, ["a"])
        self.assertEqual((result.status, result.blocked_duplicates, result.tool_calls), ("done", 1, 2))
        self.assertIn("BLOCKED", script.prompts[2])
        self.assertIn('"sent": "a"', script.prompts[2])  # the model is told what happened the first time
        self.assertIn("duplicate_blocked", actions(path))

    def test_different_arguments_are_different_calls(self):
        sent = []
        send = Tool(lambda to: sent.append(to), effect=True)
        agent, _, _ = make(self.tmp, [call("send", to="a"), call("send", to="b"), final("ok")],
                           {"send": send}, cache=None)
        result = agent.run("t")
        self.assertEqual((sent, result.blocked_duplicates), (["a", "b"], 0))

    def test_a_read_only_tool_may_repeat_with_the_same_arguments(self):
        calls = []
        look = lambda q: calls.append(q) or {"q": q}
        replies = [call("look", q="x"), call("look", q="x"), final("ok")]
        agent, _, _ = make(self.tmp, replies, {"look": look}, cache=None)
        self.assertEqual(agent.run("t").status, "done")
        self.assertEqual(calls, ["x", "x"])

    def test_a_failed_side_effect_can_be_tried_again(self):
        attempts = []

        def flaky(to):
            attempts.append(to)
            if len(attempts) == 1:
                raise ConnectionError("smtp down")
            return {"sent": to}
        replies = [call("send", to="a"), call("send", to="a"), final("ok")]
        agent, script, _ = make(self.tmp, replies, {"send": Tool(flaky, effect=True)}, cache=None)
        result = agent.run("t")
        self.assertEqual((result.status, len(attempts), result.blocked_duplicates), ("done", 2, 0))
        self.assertIn("ConnectionError", script.prompts[1])

    def test_a_tool_error_is_shown_to_the_model_not_raised(self):
        replies = [call("echo", wrong="x"), final("ok")]
        agent, script, _ = make(self.tmp, replies)
        self.assertEqual(agent.run("t").status, "done")
        self.assertIn("TypeError", script.prompts[1])

    def test_a_guard_does_not_cross_runs(self):
        sent = []
        send = Tool(lambda to: sent.append(to), effect=True)
        replies = [call("send", to="a"), final("one"), call("send", to="a"), final("two")]
        agent, _, _ = make(self.tmp, replies, {"send": send}, cache=None)
        self.assertEqual(agent.run("first").status, "done")
        self.assertEqual(agent.run("second").status, "done")
        self.assertEqual(sent, ["a", "a"])  # each run is allowed one send


class TestLoopWatchdog(Base):
    def test_the_same_call_over_and_over_is_stopped(self):
        agent, script, path = make(self.tmp, [call("echo", text="x")] * 9, cache=None)
        result = agent.run("t")
        self.assertEqual(result.status, "halted")
        self.assertTrue(result.reason.startswith("loop detected"))
        self.assertEqual(result.model_calls, 3)
        self.assertTrue(result.findings)
        self.assertIn("loop_halt", actions(path))

    def test_changing_arguments_are_not_a_loop(self):
        replies = [call("echo", text=str(i)) for i in range(5)] + [final("ok")]
        agent, _, _ = make(self.tmp, replies, cache=None)
        self.assertEqual(agent.run("t").status, "done")

    def test_two_calls_that_alternate_forever_are_stopped(self):
        replies = [call("echo", text="a"), call("echo", text="b")] * 6
        agent, _, _ = make(self.tmp, replies, cache=None)
        result = agent.run("t")
        self.assertEqual(result.status, "halted")
        self.assertLess(result.model_calls, 8)

    def test_the_watchdog_can_be_tuned(self):
        agent, _, _ = make(self.tmp, [call("echo", text="x")] * 9, cache=None,
                           watchdog_options={"min_repeats": 5, "same_message": 5})
        self.assertEqual(agent.run("t").model_calls, 5)


class TestCompaction(Base):
    BIG = "alpha line with the refund limit of 200 dollars. " + "filler text about pallets. " * 120

    def test_a_long_history_is_compacted_and_the_task_survives(self):
        big = lambda name: self.BIG + name
        replies = [call("big", name="a"), call("big", name="b"), call("big", name="c"), final("ok")]
        agent, script, path = make(self.tmp, replies, {"big": big}, context_budget=500, keep_last=2,
                                   facts=["refund limit"], cache=None)
        result = agent.run("Find the refund limit for order 1042.")
        self.assertEqual(result.status, "done")
        self.assertGreaterEqual(result.compactions, 1)
        self.assertIn("compacted", actions(path))
        self.assertIn("Find the refund limit for order 1042.", script.prompts[-1])
        entry = next(json.loads(l) for l in path.read_text().splitlines() if '"compacted"' in l)
        self.assertLess(entry["data"]["after_tokens"], entry["data"]["before_tokens"])
        self.assertEqual(entry["data"]["facts"]["lost"], [])

    def test_a_short_history_is_left_alone(self):
        agent, _, path = make(self.tmp, [call("echo", text="a"), final("ok")], context_budget=2000)
        self.assertEqual(agent.run("t").compactions, 0)
        self.assertNotIn("compacted", actions(path))


class TestCache(Base):
    def test_a_repeated_task_costs_no_model_calls(self):
        cache = SimilarCache()
        agent, script, _ = make(self.tmp, [call("echo", text="a"), final("answer")], cache=cache)
        first = agent.run("Tell Ana the status of order 1042.")
        again = agent.run("Please tell Ana the status of order 1042")
        self.assertEqual((first.model_calls, again.model_calls), (2, 0))
        self.assertEqual((again.cache_hits, again.answer), (2, "answer"))
        self.assertEqual(len(script.prompts), 2)

    def test_a_different_number_is_not_a_cache_hit(self):
        agent, script, path = make(self.tmp, [call("echo", text="a"), final("one"), call("echo", text="b"), final("two")])
        agent.run("Tell Ana the status of order 1042.")
        second = agent.run("Tell Ana the status of order 1043.")
        self.assertEqual((second.cache_hits, second.model_calls, second.answer), (0, 2, "two"))
        self.assertIn("cache_refused", actions(path))

    def test_an_empty_shared_cache_is_still_used(self):
        # an empty SimilarCache has length 0, which must not count as "no cache"
        cache = SimilarCache()
        agent, _, _ = make(self.tmp, [final("x")], cache=cache)
        agent.run("t")
        self.assertEqual(len(cache), 1)

    def test_cache_off_means_the_model_is_always_called(self):
        agent, script, _ = make(self.tmp, [final("x"), final("x")], cache=None)
        agent.run("same task")
        agent.run("same task")
        self.assertEqual(len(script.prompts), 2)

    def test_unusable_replies_are_never_cached(self):
        cache = SimilarCache()
        agent, _, _ = make(self.tmp, ["garbage", call("echo", text="a"), final("ok")], cache=cache)
        agent.run("t")
        self.assertEqual(len(cache), 2)  # the tool call and the final, not the garbage

    def test_agents_with_different_instructions_do_not_share_answers(self):
        cache = SimilarCache()
        one, _, _ = make(self.tmp, [final("polite")], cache=cache, system="Be polite.")
        two, script2, _ = make(self.tmp, [final("terse")], cache=cache, system="Be terse.")
        one.run("same task")
        self.assertEqual(two.run("same task").answer, "terse")
        self.assertEqual(len(script2.prompts), 1)


class TestLedgerAndSetup(Base):
    def test_the_ledger_verifies_and_shows_a_tampered_line(self):
        agent, _, path = make(self.tmp, [call("echo", text="a"), final("ok")], cache=None)
        result = agent.run("t")
        check = verify_file(path)
        self.assertTrue(check.ok)
        self.assertEqual((check.entries, check.head), (result.ledger_count, result.ledger_head))
        lines = path.read_text().splitlines()
        lines[2] = lines[2].replace('"echo"', '"evil"')
        path.write_text("\n".join(lines) + "\n")
        self.assertFalse(verify_file(path).ok)

    def test_the_run_is_recorded_in_order(self):
        agent, _, path = make(self.tmp, [call("echo", text="a"), final("ok")], cache=None)
        agent.run("t")
        self.assertEqual(actions(path), ["run_started", "model_call", "tool_ran", "model_call", "done", "run_finished"])

    def test_two_runs_share_one_ledger(self):
        agent, _, path = make(self.tmp, [final("a"), final("b")], cache=None)
        first, second = agent.run("one"), agent.run("two")
        self.assertEqual(second.ledger_count, first.ledger_count + 4)
        self.assertTrue(verify_file(path).ok)

    def test_the_result_can_be_written_as_json(self):
        agent, _, _ = make(self.tmp, [call("echo", text="x")] * 4, cache=None)
        text = json.dumps(agent.run("t").as_dict())
        self.assertIn("loop detected", text)

    def test_bad_settings_are_rejected_up_front(self):
        path = Path(self.tmp) / "l"
        tool = {"echo": lambda text: text}
        for kwargs in ({"max_steps": 0}, {"max_model_calls": True}, {"context_budget": 5},
                       {"max_retries": -1}, {"watchdog_options": {"min_repeats": 1}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Agent(Script([]), tool, path, **kwargs)
        with self.assertRaises(ValueError):
            Agent("not callable", tool, path)
        with self.assertRaises(ValueError):
            Agent(Script([]), {}, path)
        with self.assertRaises(ValueError):
            Agent(Script([]), {"x": Tool("nope")}, path)

    def test_an_empty_task_is_rejected(self):
        agent, _, _ = make(self.tmp, [])
        for task in ("", "   ", None):
            with self.subTest(task=task), self.assertRaises(ValueError):
                agent.run(task)

    def test_the_agent_works_as_a_context_manager(self):
        with make(self.tmp, [final("ok")])[0] as agent:
            self.assertEqual(agent.run("t").status, "done")


if __name__ == "__main__":
    unittest.main()
