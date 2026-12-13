"""Regression test cho các lỗi tìm được khi review."""
import http.client
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

import common.llm as llm
import run_samples
from helpdesk.agent import HarnessConfig, LoopDetector, StopReason, run
from helpdesk.classifier import classify
from helpdesk.schemas import Intent
from helpdesk.tools import check_inventory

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

    def test_order_hidden_without_customer_phone(self):
        calls = [("lookup_order", {"order_id": "TN1024", "phone": "0901234567"})]   # model tự bịa SĐT
        r = run("Đơn TN1024 đâu rồi?", fake=script(*calls), **QUIET)
        step = next(line for line in r.trace if "step 1" in line)
        self.assertIn("cần SĐT", step)
        self.assertNotIn("AirBuds", step)
        self.assertIn("SĐT", run("Đơn TN1024 đâu rồi?", **QUIET).answer)

    def test_explicit_return_request_beats_warranty(self):
        self.assertEqual(classify("Mình muốn đổi trả vì sạc bị hỏng").intent, Intent.RETURN_REFUND)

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


class ClassifierRegressionTest(unittest.TestCase):
    def test_phrasings_missed_before(self):
        cases = {
            "TN1024 tới chưa?": Intent.ORDER_STATUS,
            unicodedata.normalize("NFD", "Shop còn tai nghe không?"): Intent.STOCK_CHECK,
            "Tai nghe AirBuds Pro còn ko shop?": Intent.STOCK_CHECK,
            "Shop có bán chuột không?": Intent.STOCK_CHECK,
            "Đổi thời gian giao hàng giúp mình": Intent.CHANGE_DELIVERY,
            "Cho mình hỏi đơn giản thôi, shop mở mấy giờ?": Intent.OTHER,
        }
        for text, intent in cases.items():
            with self.subTest(text=text):
                self.assertEqual(classify(text).intent, intent)

    def test_phone_not_cut_from_longer_number(self):
        self.assertIsNone(classify("mã vận đơn 1230901234567899").phone)


class InventoryRegressionTest(unittest.TestCase):
    def test_matches_whole_words_only(self):
        for fragment in ["an", "on", "ai"]:
            self.assertIn("error", check_inventory(fragment))

    def test_matches_partial_product_name(self):
        self.assertEqual(check_inventory("sạc 65w")["sku"], "CHG-065")
        self.assertEqual(check_inventory("chuột M210")["sku"], "MSE-210")
        self.assertEqual(check_inventory("tai nghe AirBuds Pro còn ko shop?")["sku"], "AUD-001")


class RealModeRegressionTest(unittest.TestCase):
    def test_dropped_connection_becomes_llm_error(self):
        for exc in [http.client.RemoteDisconnected("x"), ConnectionResetError("x")]:
            with mock.patch.dict("os.environ", {"FITAI_API_KEY": "k"}), \
                    mock.patch("urllib.request.urlopen", side_effect=exc), self.assertRaises(llm.LLMError):
                llm._real_chat([], [])

    def test_null_message_is_llm_error(self):
        with self.assertRaises(llm.LLMError):
            llm.parse_reply({"choices": [{"message": None}]})

    def test_strips_unopened_think(self):
        reply = llm.parse_reply({"choices": [{"message": {"content": "nghĩ...</think>Chào"}}]})
        self.assertEqual(reply["content"], "Chào")

    def test_api_failure_keeps_previous_output(self):
        def broken(question, config, log):
            return run(question, config, fake=failing, log=log)

        def failing(messages, tools):
            raise llm.LLMError("429")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "buoi1.txt"
            out.write_text("cũ", encoding="utf-8")
            with mock.patch.object(run_samples, "OUT", out), mock.patch.object(run_samples, "run", broken), \
                    mock.patch("builtins.print"), self.assertRaises(SystemExit):
                run_samples.main()
            self.assertEqual(out.read_text(encoding="utf-8"), "cũ")


if __name__ == "__main__":
    unittest.main()
