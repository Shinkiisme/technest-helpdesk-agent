"""Test phần gọi model thật mà KHÔNG gọi mạng: urlopen được thay bằng bản giả."""
import io
import json
import os
import unittest
import urllib.error
from unittest import mock

import common.llm as llm
from helpdesk.agent import HarnessConfig, StopReason, run
from helpdesk.classifier import classify
from helpdesk.schemas import Intent

QUIET = dict(log=lambda line: None)


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _ok(payload):
    return mock.patch("urllib.request.urlopen", return_value=_Resp(json.dumps(payload).encode()))


def _http_error(code, body=b'{"error": "x"}'):
    err = urllib.error.HTTPError("https://api-fit.hcmus.edu.vn/v1/chat/completions", code, "err", {}, io.BytesIO(body))
    return mock.patch("urllib.request.urlopen", side_effect=err)


@mock.patch.dict(os.environ, {"FITAI_API_KEY": "test-key"})
class RealClientTest(unittest.TestCase):
    def test_defaults_point_to_fit_ai(self):
        self.assertEqual(llm.DEFAULT_BASE_URL, "https://api-fit.hcmus.edu.vn/v1")
        self.assertEqual(llm.DEFAULT_MODEL, "Qwen-27B")

    def test_parses_tool_calls_and_strips_think(self):
        payload = {"choices": [{"message": {"content": "<think>suy nghĩ</think>", "tool_calls": [
            {"id": "a1", "function": {"name": "lookup_order", "arguments": '{"order_id": "TN1024"}'}},
            {"id": "a2", "function": {"name": "check_inventory", "arguments": "not json"}}]}}]}
        with _ok(payload) as urlopen:
            reply = llm._real_chat([{"role": "user", "content": "hi"}], [])
        req = urlopen.call_args[0][0]
        self.assertEqual(req.full_url, "https://api-fit.hcmus.edu.vn/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer test-key")
        self.assertFalse(req.get_header("User-agent", "Python-urllib").startswith("Python-urllib"))
        self.assertEqual(reply["content"], "")
        self.assertEqual(reply["tool_calls"][0]["args"], {"order_id": "TN1024"})
        self.assertIn("__unparsed__", reply["tool_calls"][1]["args"])

    def test_401_explains_key_rotated_or_revoked(self):
        with _http_error(401), self.assertRaises(llm.LLMError) as cm:
            llm._real_chat([], [])
        self.assertEqual(cm.exception.status, 401)
        self.assertIn("FITAI_API_KEY", str(cm.exception))

    def test_429_explains_budget_or_parallel_limit(self):
        with _http_error(429), self.assertRaises(llm.LLMError) as cm:
            llm._real_chat([], [])
        self.assertIn("4 request song song", str(cm.exception))

    def test_missing_key(self):
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(llm.LLMError) as cm:
            llm._real_chat([], [])
        self.assertIn("FITAI_API_KEY", str(cm.exception))

    def test_bad_response_shape(self):
        with _ok({"oops": 1}), self.assertRaises(llm.LLMError):
            llm._real_chat([], [])


@mock.patch.dict(os.environ, {"FITAI_API_KEY": "test-key"})
class RealModeLoopTest(unittest.TestCase):
    def test_full_loop_against_mocked_server(self):
        """Server giả: lượt 1 gọi tool, lượt 2 trả lời. Kiểm tra cả request gửi lên."""
        turns = [
            {"choices": [{"message": {"content": None, "tool_calls": [
                {"id": "t1", "function": {"name": "check_inventory", "arguments": '{"product": "AirBuds Pro"}'}}]}}]},
            {"choices": [{"message": {"content": "Còn 16 tai nghe AirBuds Pro.", "tool_calls": []}}]},
        ]
        sent = []

        def fake_urlopen(req, timeout):
            sent.append(json.loads(req.data))
            return _Resp(json.dumps(turns[len(sent) - 1]).encode())
        with mock.patch.object(llm, "REAL", True), mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            r = run("Shop còn tai nghe AirBuds Pro không?", HarnessConfig(), **QUIET)
        self.assertEqual(r.stop_reason, StopReason.FINAL_ANSWER)
        self.assertEqual(r.answer, "Còn 16 tai nghe AirBuds Pro.")
        self.assertEqual(sent[0]["model"], "Qwen-27B")
        self.assertEqual([t["function"]["name"] for t in sent[0]["tools"]], ["lookup_order", "check_inventory"])
        self.assertEqual(sum(m["role"] == "system" for m in sent[0]["messages"]), 1)
        self.assertEqual(sent[1]["messages"][-1]["role"], "tool")


class HarnessWithRealErrorsTest(unittest.TestCase):
    def test_llm_error_stops_and_hands_off(self):
        def broken(messages, tools):
            raise llm.LLMError("429 Too Many Requests", status=429)
        r = run("Shop còn tai nghe AirBuds Pro không?", HarnessConfig(), fake=broken, **QUIET)
        self.assertEqual(r.stop_reason, StopReason.LLM_ERROR)
        self.assertTrue(r.handed_off)

    def test_classifier_llm_error_falls_back_to_rules(self):
        def broken(system, user):
            raise llm.LLMError("401", status=401)
        r = run("Shop còn tai nghe AirBuds Pro không?", HarnessConfig(), classifier_llm=broken, **QUIET)
        self.assertEqual(r.classification.intent, Intent.STOCK_CHECK)
        self.assertEqual(r.stop_reason, StopReason.FINAL_ANSWER)

    def test_classifier_accepts_fenced_json(self):
        raw = 'Đây là kết quả:\n```json\n{"intent": "order_status", "order_id": "TN1031", "phone": null}\n```'
        c = classify("x", llm=lambda s, u: raw)
        self.assertEqual((c.intent, c.order_id), (Intent.ORDER_STATUS, "TN1031"))


if __name__ == "__main__":
    unittest.main()
