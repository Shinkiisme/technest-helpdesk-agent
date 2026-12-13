"""Vòng lặp agent của TechNest helpdesk, dựng theo s1_03 (vòng lặp tự viết) và s1_04
(điều kiện dừng do harness kiểm tra, không phải do model).

Mỗi bước: dựng context -> model chọn hành động -> harness kiểm tra rồi chạy tool
-> thêm observation -> kiểm tra điều kiện dừng.

Điều kiện dừng (harness kiểm tra):
  1. final_answer      model trả lời, không gọi tool nữa                  (s1_03)
  2. budget_exhausted  hết ngân sách bước max_steps                       (s1_03)
  3. loop_detected     cùng tool + cùng tham số bị gọi quá max_repeats    (s1_04)
  4. too_many_errors   quá max_tool_errors observation lỗi liên tiếp      (thêm)
  5. llm_error         gọi model thật bị lỗi (401 key hỏng, 429 hết quota...) (thêm)
Với 2, 3, 4, 5 agent KHÔNG bịa câu trả lời mà chuyển cho nhân viên (hand off to a human).

Lớp bảo vệ trước khi chạy tool:
  - tên tool lạ          -> observation {"error": "unknown tool"}
  - tham số sai schema   -> observation {"error": "invalid arguments", "details": [...]}
  - tool ném exception   -> observation {"error": "tool crashed: ..."}
"""
import argparse
import json
import re
import sys
import unicodedata
import zlib
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, Field, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.llm import REAL, LLMError, assistant_msg, chat, complete, tool_msg, tool_results  # noqa: E402

from .classifier import classify, classify_rules  # noqa: E402
from .schemas import Intent, IntentClassification  # noqa: E402
from .tools import REGISTRY  # noqa: E402

SCHEMAS = [spec.schema_for_llm() for spec in REGISTRY.values()]

SYSTEM = (
    "Bạn là nhân viên chăm sóc khách hàng của TechNest, cửa hàng phụ kiện điện thoại và laptop. "
    "Chỉ dùng tool để lấy dữ kiện về đơn hàng và tồn kho, không tự bịa. "
    "Tra đơn cần mã đơn dạng TN + 4 số và SĐT đặt hàng; khách chưa đưa đủ thì hỏi lại, đừng gọi tool. "
    "Đổi trả, đổi thông tin giao hàng và bảo hành thì ghi nhận rồi báo sẽ chuyển nhân viên. "
    "Trả lời ngắn gọn bằng tiếng Việt, xưng 'TechNest' và gọi khách là 'anh/chị'."
)

HANDOFF = ("TechNest đã chuyển yêu cầu của anh/chị cho nhân viên hỗ trợ, "
           "nhân viên sẽ liên hệ lại sớm. Mã yêu cầu: {ticket}.")


# Agent chỉ ghi nhận các loại này, việc xử lý thật là của nhân viên
NEEDS_STAFF = {Intent.RETURN_REFUND, Intent.CHANGE_DELIVERY, Intent.WARRANTY, Intent.OTHER}


class StopReason(str, Enum):
    FINAL_ANSWER = "final_answer"
    BUDGET_EXHAUSTED = "budget_exhausted"
    LOOP_DETECTED = "loop_detected"
    TOO_MANY_ERRORS = "too_many_errors"
    LLM_ERROR = "llm_error"


class HarnessConfig(BaseModel):
    max_steps: int = Field(6, ge=1)                  # ngân sách bước: số lần gọi model tối đa
    max_repeats: Optional[int] = Field(2, ge=1)      # None = tắt bộ phát hiện lặp
    max_tool_errors: int = Field(3, ge=1)            # số observation lỗi liên tiếp tối đa


class RunResult(BaseModel):
    question: str
    classification: IntentClassification
    stop_reason: StopReason
    steps: int
    answer: str
    handed_off: bool
    trace: list[str]


# --------------------------------------------------------------------------------------
# Bộ phát hiện lặp (theo s1_04): đếm khoá = tên tool + JSON tham số đã sort key.
# --------------------------------------------------------------------------------------
class LoopDetector:
    def __init__(self, max_repeats: Optional[int]):
        self.max_repeats = max_repeats
        self.seen: dict[str, int] = {}

    @staticmethod
    def key(name: str, args: dict) -> str:
        # không phân biệt hoa thường: "airbuds pro" và "AirBuds Pro" là cùng một lời gọi
        return (name + json.dumps(args, sort_keys=True, ensure_ascii=False)).casefold()

    def record(self, name: str, args: dict) -> int:
        k = self.key(name, args)
        self.seen[k] = self.seen.get(k, 0) + 1
        return self.seen[k]

    def tripped(self, count: int) -> bool:
        return bool(self.max_repeats) and count > self.max_repeats


def execute_tool(name: str, args: dict) -> tuple[dict, dict]:
    """Kiểm tra rồi chạy tool. Trả (observation, args_đã_chuẩn_hoá). Không bao giờ raise."""
    spec = REGISTRY.get(name)
    if spec is None:
        return {"error": f"unknown tool '{name}'", "available": list(REGISTRY)}, args
    try:
        clean = spec.args_model.model_validate(args).model_dump()
    except ValidationError as e:
        details = [f"{'.'.join(map(str, err['loc'])) or 'args'}: {err['msg']}" for err in e.errors()]
        return {"error": "invalid arguments", "details": details}, args
    try:
        return spec.fn(**clean), clean
    except Exception as e:  # tool hỏng không được làm sập cả agent
        return {"error": f"tool crashed: {type(e).__name__}: {e}"}, clean


# --------------------------------------------------------------------------------------
# Model giả (offline) - quyết định giống một model gọi tool, để demo chạy không cần API key.
# Giống s1_04, model này "không bỏ cuộc": tool báo lỗi thì nó gọi lại y hệt. Harness phải
# tự phát hiện và dừng nó.
# --------------------------------------------------------------------------------------
PRODUCT_RE = re.compile(r"(?:còn|có)\s+(?:bán\s+)?(.+?)\s+(?:không|ko|hông|hem)\b", re.IGNORECASE)


def _last_user(messages):
    text = next(m["content"] for m in reversed(messages) if m["role"] == "user")
    return unicodedata.normalize("NFC", text)


def _last_call(messages):
    for m in reversed(messages):
        if m["role"] == "assistant" and m.get("tool_calls"):
            c = m["tool_calls"][-1]
            return {"name": c["function"]["name"], "args": json.loads(c["function"]["arguments"])}
    return None


def _fmt_vnd(n: int) -> str:
    return f"{n:,}".replace(",", ".") + "đ"


def fake_model(messages, tools):
    question = _last_user(messages)
    cls = classify(question)
    seen = tool_results(messages)
    cid = f"c{len(seen)}"

    if seen:
        last = seen[-1]
        if "error" in last:                           # mô phỏng model cứ thử lại
            return {"content": None, "tool_calls": [{"id": cid, **_last_call(messages)}]}
        if "order_id" in last:
            eta = f", dự kiến giao {last['eta']}" if last["status"] in ("processing", "shipping") else ""
            return {"content": f"Đơn {last['order_id']} ({', '.join(last['items'])}) hiện {last['status_vi']}, "
                               f"vị trí: {last['location']}{eta}. Cập nhật lúc {last['last_update']}.",
                    "tool_calls": []}
        if "sku" in last:
            if not last["in_stock"]:
                return {"content": f"{last['name']} hiện đã hết hàng ở tất cả chi nhánh.", "tool_calls": []}
            where = ", ".join(f"{k}: {v}" for k, v in last["by_location"].items() if v > 0)
            return {"content": f"{last['name']} còn {last['total']} sản phẩm ({where}), "
                               f"giá {_fmt_vnd(last['price_vnd'])}.", "tool_calls": []}

    if cls.intent == Intent.ORDER_STATUS:
        if not cls.order_id:
            return {"content": "Anh/chị cho TechNest xin mã đơn (dạng TN + 4 số) để tra giúp nhé.",
                    "tool_calls": []}
        if not cls.phone:
            return {"content": "Anh/chị cho TechNest xin SĐT đặt hàng để xác minh đơn nhé.", "tool_calls": []}
        args = {"order_id": cls.order_id, "phone": cls.phone}
        return {"content": None, "tool_calls": [{"id": cid, "name": "lookup_order", "args": args}]}
    if cls.intent == Intent.STOCK_CHECK:
        m = PRODUCT_RE.search(question)
        product = m.group(1) if m else question
        return {"content": None, "tool_calls": [{"id": cid, "name": "check_inventory", "args": {"product": product}}]}
    return {"content": f"TechNest đã ghi nhận yêu cầu ({cls.intent.value}) và sẽ chuyển nhân viên phụ trách "
                       "liên hệ anh/chị.", "tool_calls": []}


# --------------------------------------------------------------------------------------
# Vòng lặp chính
# --------------------------------------------------------------------------------------
def run(question: str, config: HarnessConfig = HarnessConfig(),
        fake: Callable = fake_model, log: Callable[[str], None] = print,
        classifier_llm: Optional[Callable[[str, str], str]] = complete if REAL else None) -> RunResult:
    trace: list[str] = []

    def note(line: str):
        trace.append(line)
        log(line)

    try:                                               # tính năng 1, kết quả đã qua Pydantic
        classification = classify(question, llm=classifier_llm)
    except LLMError as e:                              # model lỗi thì vẫn phân loại được bằng luật
        note(f"  classifier: model lỗi, dùng bộ luật ({e})")
        classification = classify(question)
    note(f"  intent: {classification.model_dump_json()}")

    # Một system message duy nhất: một số chat template (vd. Qwen) không nhận nhiều system message.
    messages = [{"role": "system", "content": SYSTEM + "\n\nPhân loại ý định (do harness tính): "
                 + classification.model_dump_json()},
                {"role": "user", "content": question}]
    # SĐT xác minh chỉ lấy từ tin nhắn của khách (bằng regex), không lấy từ model
    customer_phone = classify_rules(question).phone
    detector = LoopDetector(config.max_repeats)
    consecutive_errors = 0

    def stop(reason: StopReason, step: int, why: str) -> RunResult:
        ticket = f"HD-{zlib.crc32(question.encode()) % 10000:04d}"   # cố định giữa các lần chạy
        note(f"  STOP {reason.value} at step {step}: {why}")
        return RunResult(question=question, classification=classification, stop_reason=reason, steps=step,
                         answer=HANDOFF.format(ticket=ticket), handed_off=True, trace=trace)

    for step in range(1, config.max_steps + 1):       # điều kiện dừng 2: ngân sách bước
        try:
            reply = chat(messages, SCHEMAS, fake=fake)  # model chọn hành động tiếp theo
        except LLMError as e:                          # điều kiện dừng 5: model lỗi
            return stop(StopReason.LLM_ERROR, step, str(e))
        messages.append(assistant_msg(reply))
        if not reply["tool_calls"]:                    # điều kiện dừng 1: có câu trả lời
            if not (reply["content"] or "").strip():
                return stop(StopReason.LLM_ERROR, step, "model trả về câu trả lời rỗng")
            note(f"  step {step}: final answer")
            return RunResult(question=question, classification=classification,
                             stop_reason=StopReason.FINAL_ANSWER, steps=step, answer=reply["content"],
                             handed_off=classification.intent in NEEDS_STAFF, trace=trace)
        for call in reply["tool_calls"]:
            name, args = call["name"], call.get("args") or {}
            if name == "lookup_order" and isinstance(args, dict):
                args = {**args, "phone": customer_phone}
            # Chuẩn hoá tham số trước khi đếm, để 'tn1024' và 'TN1024' tính là cùng một lời gọi
            spec = REGISTRY.get(name)
            try:
                key_args = spec.args_model.model_validate(args).model_dump() if spec else args
            except ValidationError:
                key_args = args
            count = detector.record(name, key_args)
            if detector.tripped(count):                # điều kiện dừng 3: lặp
                return stop(StopReason.LOOP_DETECTED, step,
                            f"{name}({json.dumps(key_args, ensure_ascii=False)}) lần thứ {count} "
                            f"> max_repeats={config.max_repeats} -> chuyển nhân viên")
            result, _ = execute_tool(name, args)
            note(f"  step {step}: {name}({json.dumps(args, ensure_ascii=False)}) -> "
                 f"{json.dumps(result, ensure_ascii=False)}")
            messages.append(tool_msg(call["id"], result))
            consecutive_errors = consecutive_errors + 1 if "error" in result else 0
            if consecutive_errors >= config.max_tool_errors:   # điều kiện dừng 4: lỗi liên tiếp
                return stop(StopReason.TOO_MANY_ERRORS, step,
                            f"{consecutive_errors} lỗi tool liên tiếp -> chuyển nhân viên")
    return stop(StopReason.BUDGET_EXHAUSTED, config.max_steps,
                f"hết ngân sách {config.max_steps} bước mà chưa có câu trả lời")


if __name__ == "__main__":
    from common.llm import mode
    ap = argparse.ArgumentParser(description="TechNest helpdesk agent (thêm --real để gọi model thật)")
    ap.add_argument("question")
    ap.add_argument("--budget", type=int, default=6, help="ngân sách bước (số lần gọi model)")
    ap.add_argument("--max-repeats", type=int, default=2, help="0 = tắt bộ phát hiện lặp")
    ap.add_argument("--max-tool-errors", type=int, default=3)
    a = ap.parse_args()
    print("mode:", mode())
    r = run(a.question, HarnessConfig(max_steps=a.budget, max_repeats=a.max_repeats or None,
                                      max_tool_errors=a.max_tool_errors))
    print(f"[{r.stop_reason.value}] {r.answer}")
