"""Regression test cho các lỗi tìm được khi review."""
import unittest

from pydantic import ValidationError

from helpdesk.agent import HarnessConfig, LoopDetector, StopReason, run

QUIET = dict(log=lambda line: None)


def script(*calls):
    """Model giả gọi lần lượt các tool đã cho, hết thì trả câu trả lời rỗng."""
    it = iter(calls)

    def fake(messages, tools):
        call = next(it, None)
        if call is None:
            return {"content": "", "tool_calls": []}
        return {"content": None, "tool_calls": [{"id": str(len(messages)), "name": call[0], "args": call[1]}]}
    return fake


class HarnessRegressionTest(unittest.TestCase):
    def test_model_cannot_drop_customer_phone(self):
        calls = [("lookup_order", {"order_id": "TN1024"})]
        r = run("Đơn TN1024, sđt 0999999999", fake=script(*calls), **QUIET)
        step = next(line for line in r.trace if "step 1" in line)
        self.assertIn("không khớp", step)
        self.assertNotIn("AirBuds", step)

    def test_empty_answer_hands_off(self):
        r = run("x", fake=script(), **QUIET)
        self.assertEqual(r.stop_reason, StopReason.LLM_ERROR)
        self.assertTrue(r.handed_off)
        self.assertTrue(r.answer)

    def test_staff_intents_are_handed_off(self):
        self.assertTrue(run("Bàn phím bị liệt phím, bảo hành sao?", **QUIET).handed_off)

    def test_config_rejects_non_positive_limits(self):
        for bad in [dict(max_steps=0), dict(max_repeats=-1), dict(max_tool_errors=0)]:
            with self.assertRaises(ValidationError):
                HarnessConfig(**bad)

    def test_loop_key_ignores_case(self):
        self.assertEqual(LoopDetector.key("t", {"p": "AirBuds"}), LoopDetector.key("t", {"p": "airbuds"}))


if __name__ == "__main__":
    unittest.main()
