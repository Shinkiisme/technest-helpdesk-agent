import unittest

from helpdesk.agent import HarnessConfig, LoopDetector, StopReason, execute_tool, run

QUIET = dict(log=lambda line: None)


def always(name, args):
    """Model giả luôn gọi cùng một tool với cùng tham số."""
    def fake(messages, tools):
        return {"content": None, "tool_calls": [{"id": f"c{len(messages)}", "name": name, "args": args}]}
    return fake


class StopConditionsTest(unittest.TestCase):
    def test_final_answer(self):
        r = run("Shop còn tai nghe AirBuds Pro không?", **QUIET)
        self.assertEqual(r.stop_reason, StopReason.FINAL_ANSWER)
        self.assertEqual(r.steps, 2)
        self.assertFalse(r.handed_off)

    def test_budget_exhausted_without_detector(self):
        cfg = HarnessConfig(max_steps=4, max_repeats=None, max_tool_errors=99)
        r = run("Đơn TN9999 đâu rồi? sđt 0912345678", cfg, **QUIET)
        self.assertEqual(r.stop_reason, StopReason.BUDGET_EXHAUSTED)
        self.assertEqual(r.steps, 4)
        self.assertTrue(r.handed_off)

    def test_loop_detected_before_budget(self):
        r = run("Đơn TN9999 đâu rồi? sđt 0912345678", HarnessConfig(max_steps=10, max_repeats=2), **QUIET)
        self.assertEqual(r.stop_reason, StopReason.LOOP_DETECTED)
        self.assertEqual(r.steps, 3)

    def test_loop_detector_counts_normalized_args(self):
        calls = iter([{"order_id": "tn1024"}, {"order_id": "TN1024"}, {"order_id": " TN1024"}])

        def fake(messages, tools):
            return {"content": None, "tool_calls": [{"id": "x", "name": "lookup_order", "args": next(calls)}]}
        r = run("Đơn TN1024?", HarnessConfig(max_repeats=2), fake=fake, **QUIET)
        self.assertEqual(r.stop_reason, StopReason.LOOP_DETECTED)

    def test_too_many_errors_with_different_args(self):
        ids = iter(f"TN90{i:02d}" for i in range(20))

        def fake(messages, tools):
            return {"content": None, "tool_calls": [{"id": "x", "name": "lookup_order",
                                                     "args": {"order_id": next(ids)}}]}
        r = run("Đơn?", HarnessConfig(max_steps=10, max_tool_errors=3), fake=fake, **QUIET)
        self.assertEqual(r.stop_reason, StopReason.TOO_MANY_ERRORS)
        self.assertEqual(r.steps, 3)

    def test_unknown_tool_does_not_crash(self):
        r = run("x", HarnessConfig(max_steps=2, max_tool_errors=99), fake=always("refund_money", {}), **QUIET)
        self.assertEqual(r.stop_reason, StopReason.BUDGET_EXHAUSTED)
        self.assertIn("unknown tool", r.trace[1])


class GuardsTest(unittest.TestCase):
    def test_invalid_args_become_observation(self):
        obs, _ = execute_tool("lookup_order", {"order_id": "abc"})
        self.assertEqual(obs["error"], "invalid arguments")
        obs, _ = execute_tool("check_inventory", {})
        self.assertEqual(obs["error"], "invalid arguments")

    def test_valid_args_are_normalized(self):
        obs, clean = execute_tool("lookup_order", {"order_id": "tn1007", "phone": "0987654321"})
        self.assertEqual(clean["order_id"], "TN1007")
        self.assertEqual(obs["status"], "delivered")

    def test_loop_detector_key_ignores_arg_order(self):
        d = LoopDetector(max_repeats=1)
        d.record("t", {"a": 1, "b": 2})
        self.assertTrue(d.tripped(d.record("t", {"b": 2, "a": 1})))
        self.assertFalse(LoopDetector(None).tripped(100))


if __name__ == "__main__":
    unittest.main()
