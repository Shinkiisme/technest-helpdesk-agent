"""Tính năng 2 - Hai tool CHỈ ĐỌC trên dữ liệu giả JSON trong thư mục data/.

  lookup_order(order_id, phone=None) - tra trạng thái một đơn hàng
  check_inventory(product)           - tra tồn kho một sản phẩm theo tên hoặc SKU

Tool trả về dict nhỏ, có cấu trúc (giống observation trong s1_03). Lỗi được trả về dạng
{"error": ...} thay vì raise, để vòng lặp agent đưa lỗi lại cho model như một observation.
"""
import json
import re
import unicodedata
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator

from .schemas import normalize_order_id, normalize_phone

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
STATUS_VI = {"processing": "đang chuẩn bị hàng", "shipping": "đang giao",
             "delivered": "đã giao", "cancelled": "đã huỷ"}


def _load(name: str) -> list:
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def _fold(s: str) -> str:
    """Bỏ dấu tiếng Việt + chữ thường, để 'tai nghe' khớp 'Tai nghe'."""
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def lookup_order(order_id: str = "", phone: str = None) -> dict:
    order_id = (order_id or "").strip().upper()
    if not phone:                       # kiểm tra trước khi tìm, để không lộ cả việc đơn có tồn tại
        return {"error": "cần SĐT đặt hàng để xác minh trước khi tra đơn"}
    for o in _load("orders.json"):
        if o["order_id"] == order_id:
            if phone != o["phone"]:
                # Không lộ thông tin đơn khi SĐT không khớp
                return {"error": f"SĐT không khớp với đơn {order_id}"}
            return {"order_id": o["order_id"], "status": o["status"],
                    "status_vi": STATUS_VI.get(o["status"], o["status"]),
                    "items": [f'{i["qty"]} x {i["name"]}' for i in o["items"]],
                    "carrier": o["carrier"], "location": o["location"],
                    "eta": o["eta"], "last_update": o["last_update"]}
    return {"error": f"không tìm thấy đơn {order_id}"}


def check_inventory(product: str = "") -> dict:
    q = _fold(product or "").strip()
    words = re.findall(r"\w+", q)
    if not words:
        return {"error": "thiếu tên sản phẩm"}
    for p in _load("inventory.json"):
        name = re.findall(r"\w+", _fold(p["name"]))
        # so theo từ nguyên vẹn: "an" không khớp "nhanh", còn "sạc 65w" khớp "Sạc nhanh GaN 65W"
        if q == _fold(p["sku"]) or set(words) <= set(name) or f' {" ".join(name)} ' in f' {" ".join(words)} ':
            total = sum(p["stock"].values())
            return {"sku": p["sku"], "name": p["name"], "price_vnd": p["price_vnd"],
                    "in_stock": total > 0, "total": total, "by_location": p["stock"]}
    return {"error": f"không có sản phẩm khớp '{product}'"}


# ---- Schema tham số của từng tool (harness kiểm tra TRƯỚC khi chạy tool) ----

class LookupOrderArgs(BaseModel):
    order_id: str = Field(description="Mã đơn hàng, ví dụ TN1024")
    phone: Optional[str] = Field(default=None, description="SĐT đặt hàng để xác minh, ví dụ 0901234567")

    @field_validator("order_id", mode="before")
    @classmethod
    def _check_order_id(cls, v):
        return normalize_order_id(v)

    @field_validator("phone", mode="before")
    @classmethod
    def _check_phone(cls, v):
        return normalize_phone(v)


class CheckInventoryArgs(BaseModel):
    product: str = Field(min_length=2, max_length=80, description="Tên hoặc SKU sản phẩm, ví dụ 'AirBuds Pro'")


class ToolSpec(BaseModel):
    name: str
    description: str
    fn: object
    args_model: type

    def schema_for_llm(self) -> dict:
        """Định dạng function-calling kiểu OpenAI, sinh từ chính model Pydantic."""
        params = self.args_model.model_json_schema()
        params.pop("title", None)
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": params}}


REGISTRY = {
    "lookup_order": ToolSpec(name="lookup_order", fn=lookup_order, args_model=LookupOrderArgs,
                             description="Tra trạng thái MỘT đơn hàng theo mã đơn (TN + 4 số), "
                                         "bắt buộc có SĐT đặt hàng do khách cung cấp để xác minh. Chỉ đọc."),
    "check_inventory": ToolSpec(name="check_inventory", fn=check_inventory, args_model=CheckInventoryArgs,
                                description="Tra tồn kho MỘT sản phẩm theo tên hoặc SKU, "
                                            "trả về số lượng theo từng chi nhánh. Chỉ đọc."),
}
TOOLS = {name: spec.fn for name, spec in REGISTRY.items()}
