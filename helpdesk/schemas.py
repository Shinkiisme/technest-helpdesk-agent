"""Tính năng 1 - Schema Pydantic cho kết quả phân loại ý định.

Mỗi tin nhắn của khách được phân loại thành một `IntentClassification` gồm:
  intent    - một trong 5 loại yêu cầu của TechNest (xem README) hoặc "other"
  order_id  - mã đơn dạng TN + 4 chữ số, nếu khách có nhắc tới
  phone     - số điện thoại Việt Nam, chuẩn hoá về dạng 0xxxxxxxxx
"""
import re
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator

ORDER_ID_RE = re.compile(r"^TN\d{4}$")
PHONE_RE = re.compile(r"^0[35789]\d{8}$")


def normalize_order_id(v) -> Optional[str]:
    """'tn 1024' -> 'TN1024'; sai định dạng thì ValueError."""
    if v in (None, ""):
        return None
    v = str(v).strip().upper().replace(" ", "")
    if not ORDER_ID_RE.match(v):
        raise ValueError(f"order_id không đúng định dạng TN + 4 chữ số: {v!r}")
    return v


def normalize_phone(v) -> Optional[str]:
    """'+84 901.234.567' -> '0901234567'; không phải di động VN thì ValueError."""
    if v in (None, ""):
        return None
    v = re.sub(r"[\s.\-()]", "", str(v))
    if v.startswith("+84"):
        v = "0" + v[3:]
    elif v.startswith("84") and len(v) == 11:
        v = "0" + v[2:]
    if not PHONE_RE.match(v):
        raise ValueError(f"phone không phải số di động Việt Nam hợp lệ: {v!r}")
    return v


class Intent(str, Enum):
    ORDER_STATUS = "order_status"        # tra cứu trạng thái đơn hàng
    STOCK_CHECK = "stock_check"          # hỏi còn hàng / tồn kho
    RETURN_REFUND = "return_refund"      # đổi trả, hoàn tiền
    CHANGE_DELIVERY = "change_delivery"  # đổi địa chỉ / SĐT / giờ giao
    WARRANTY = "warranty"                # bảo hành, khiếu nại chất lượng
    OTHER = "other"                      # ngoài phạm vi -> chuyển nhân viên


class IntentClassification(BaseModel):
    intent: Intent = Field(description="Loại yêu cầu của khách")
    order_id: Optional[str] = Field(default=None, description="Mã đơn hàng, ví dụ TN1024")
    phone: Optional[str] = Field(default=None, description="SĐT Việt Nam, ví dụ 0901234567")

    @field_validator("order_id", mode="before")
    @classmethod
    def _check_order_id(cls, v):
        return normalize_order_id(v)

    @field_validator("phone", mode="before")
    @classmethod
    def _check_phone(cls, v):
        return normalize_phone(v)
