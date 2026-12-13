"""Tính năng 1 - Bộ phân loại ý định trả về IntentClassification.

`classify_rules` là bộ phân loại bằng luật (từ khoá + regex), chạy offline và có kết quả
cố định. `classify` nhận thêm một hàm LLM tuỳ chọn: nếu có, nó hỏi model trả JSON rồi
kiểm tra bằng Pydantic; JSON sai schema thì quay về bộ luật.
"""
import json
import re
import unicodedata
from typing import Callable, Optional

from pydantic import ValidationError

from .schemas import Intent, IntentClassification

# Thứ tự quan trọng: ý định cụ thể hơn được xét trước.
KEYWORDS = [
    (Intent.RETURN_REFUND, ["đổi trả", "trả hàng", "hoàn tiền"]),   # khách nói rõ muốn gì thì ưu tiên
    (Intent.WARRANTY, ["bảo hành", "khiếu nại", "liệt phím", "bị hư", "hỏng", "kém chất lượng"]),
    (Intent.RETURN_REFUND, ["đổi cái khác", "bị lỗi", "refund"]),
    (Intent.CHANGE_DELIVERY, ["đổi địa chỉ", "đổi sđt", "đổi số", "giao lúc", "đổi giờ giao", "đổi thời gian giao", "dời ngày giao"]),
    (Intent.STOCK_CHECK, ["còn hàng", "còn không", "tồn kho", "hết hàng", "còn bán", "shop còn", "có sẵn", "còn ko", "có bán"]),
    (Intent.ORDER_STATUS, ["đơn", "giao tới đâu", "khi nào giao", "kiểm tra đơn", "tra đơn", "vận chuyển"]),
]

ORDER_ID_FIND = re.compile(r"\bTN\s?\d{4}\b", re.IGNORECASE)
PHONE_FIND = re.compile(r"(?<!\d)(?:\+84|84|0)[\s.\-]?[35789](?:[\s.\-]?\d){8}(?!\d)")


def classify_rules(text: str) -> IntentClassification:
    text = unicodedata.normalize("NFC", text)          # bàn phím macOS có thể gửi dấu dạng tổ hợp
    lower = text.lower().replace("đơn giản", "")
    intent = Intent.OTHER
    for candidate, words in KEYWORDS:
        if any(w in lower for w in words):
            intent = candidate
            break
    order = ORDER_ID_FIND.search(text)
    phone = PHONE_FIND.search(text)
    if intent == Intent.OTHER and order:               # nhắc mã đơn mà không nói gì thêm
        intent = Intent.ORDER_STATUS
    return IntentClassification(
        intent=intent,
        order_id=order.group(0) if order else None,
        phone=phone.group(0) if phone else None,
    )


PROMPT = (
    "Phân loại tin nhắn khách hàng của cửa hàng TechNest. Trả về DUY NHẤT một object JSON "
    'có khoá "intent" (một trong: ' + ", ".join(i.value for i in Intent) + '), '
    '"order_id" (dạng TN1234 hoặc null), "phone" (SĐT Việt Nam hoặc null).'
)


JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_llm_json(raw: str) -> IntentClassification:
    """Lấy object JSON đầu tiên trong câu trả lời (model hay bọc trong ```json ... ```) rồi kiểm tra."""
    m = JSON_OBJECT.search(raw or "")
    if not m:
        raise ValueError("không có JSON trong câu trả lời")
    return IntentClassification.model_validate(json.loads(m.group(0)))


def classify(text: str, llm: Optional[Callable[[str, str], str]] = None) -> IntentClassification:
    """llm(system_prompt, user_text) -> chuỗi JSON. Không có llm, hoặc model trả JSON sai schema,
    thì dùng bộ luật."""
    if llm is None:
        return classify_rules(text)
    try:
        return parse_llm_json(llm(PROMPT, text))
    except (ValueError, ValidationError):   # json.JSONDecodeError cũng là ValueError
        return classify_rules(text)
