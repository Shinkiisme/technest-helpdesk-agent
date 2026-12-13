"""Helper gọi LLM, cùng giao diện với common/llm.py của khoá học (s1_03, s1_04 import từ đây).

  chat(messages, tools, fake=fn) -> {"content": str | None, "tool_calls": [{"id", "name", "args"}]}
  assistant_msg(reply), tool_msg(call_id, result), tool_results(messages), tool_schema(...)
  mode(), MODEL, REAL

Mặc định chạy offline: `chat` gọi hàm `fake(messages, tools)` do từng demo tự viết, nên kết quả
cố định và không cần API key. Thêm `--real` vào dòng lệnh để gọi model thật qua dịch vụ FIT-AI
của khoa (API tương thích OpenAI). Cấu hình đọc từ biến môi trường hoặc file .env:

  FITAI_API_KEY=...                                   (bắt buộc khi --real, KHÔNG commit)
  FITAI_BASE_URL=https://api-fit.hcmus.edu.vn/v1      (tuỳ chọn, đây là mặc định)
  MODEL=Qwen-27B                                      (tuỳ chọn, đây là mặc định)

File này viết lại theo giao diện mà s1_03/s1_04 dùng, thay cho bản của khoá (bản đó gọi
OpenRouter/OpenAI) để chạy với FIT-AI; chỉ dùng thư viện chuẩn của Python.
"""
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# `--real` được đọc rồi gỡ khỏi sys.argv, để argparse của từng script không báo lỗi.
REAL = "--real" in sys.argv
if REAL:
    sys.argv = [a for a in sys.argv if a != "--real"]

DEFAULT_BASE_URL = "https://api-fit.hcmus.edu.vn/v1"
DEFAULT_MODEL = "Qwen-27B"
BASE_URL = os.environ.get("FITAI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
MODEL = os.environ.get("MODEL", DEFAULT_MODEL)
TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "60"))


class LLMError(RuntimeError):
    """Lỗi khi gọi model thật, đã kèm lời giải thích dễ hiểu. Harness bắt lỗi này để dừng gọn."""

    def __init__(self, message: str, status: int = None):
        super().__init__(message)
        self.status = status


def explain_http_error(status: int, body: str = "") -> str:
    """Đổi mã lỗi HTTP của dịch vụ FIT-AI thành lời giải thích."""
    detail = f" Chi tiết từ server: {body[:200]}" if body else ""
    if status == 401:
        return ("401 Unauthorized: FITAI_API_KEY sai, đã hết hạn, đã bị đổi (rotate) hoặc bị thu hồi. "
                "Lấy key mới rồi đặt lại biến môi trường FITAI_API_KEY." + detail)
    if status == 429:
        return ("429 Too Many Requests: đã dùng hết ngân sách gọi model trong ngày hoặc vượt giới hạn "
                "4 request song song. Chờ rồi chạy lại, và đừng chạy nhiều tiến trình cùng lúc." + detail)
    if status == 404:
        return (f"404 Not Found: sai base URL ({BASE_URL}) hoặc model '{MODEL}' không tồn tại." + detail)
    if status >= 500:
        return f"{status}: dịch vụ FIT-AI đang lỗi phía server, thử lại sau." + detail
    return f"HTTP {status} khi gọi {BASE_URL}." + detail


def mode() -> str:
    return f"real ({MODEL} @ {BASE_URL})" if REAL else "fake (offline, deterministic)"


def tool_schema(name: str, description: str, properties: dict, required=None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties) if required is None else required}}}


def assistant_msg(reply: dict) -> dict:
    msg = {"role": "assistant", "content": reply.get("content")}
    if reply.get("tool_calls"):
        msg["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["name"],
                                           "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                             for c in reply["tool_calls"]]
    return msg


def tool_msg(call_id: str, result) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result, ensure_ascii=False)}


def tool_results(messages: list) -> list:
    """Các observation (đã parse JSON) theo thứ tự xuất hiện."""
    out = []
    for m in messages:
        if m.get("role") == "tool":
            try:
                out.append(json.loads(m["content"]))
            except (TypeError, json.JSONDecodeError):
                out.append({"raw": m["content"]})
    return out


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _post(body: dict) -> dict:
    key = os.environ.get("FITAI_API_KEY")
    if not key:
        raise LLMError("--real cần biến môi trường FITAI_API_KEY (đặt bằng export hoặc trong file .env).")
    req = urllib.request.Request(f"{BASE_URL}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          # proxy của FIT-AI trả 403 cho User-Agent mặc định "Python-urllib"
                                          "User-Agent": "technest-helpdesk/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body_text = e.read().decode("utf-8", "replace") if e.fp else ""
        raise LLMError(explain_http_error(e.code, body_text), status=e.code) from None
    except urllib.error.URLError as e:
        raise LLMError(f"Không kết nối được tới {BASE_URL}: {e.reason}") from None
    except TimeoutError:
        raise LLMError(f"Quá {TIMEOUT_S:.0f}s mà {BASE_URL} chưa trả lời.") from None
    except (OSError, http.client.HTTPException) as e:          # server ngắt giữa chừng
        raise LLMError(f"Mất kết nối tới {BASE_URL}: {type(e).__name__}") from None
    except ValueError:                                         # JSON hỏng hoặc không phải UTF-8
        raise LLMError("Server trả về dữ liệu không phải JSON.") from None


def _clean(text):
    """Bỏ phần suy nghĩ <think>...</think> mà một số model Qwen trả kèm."""
    # một số template chỉ trả thẻ đóng </think>, phần trước nó vẫn là suy nghĩ
    return _THINK_RE.sub("", text).split("</think>")[-1].strip() if text else text


def parse_reply(data: dict) -> dict:
    """Đổi response kiểu OpenAI thành {"content", "tool_calls"} như chế độ fake."""
    try:
        msg = data["choices"][0]["message"]
        msg.get                                                # message: null cũng là sai định dạng
    except (KeyError, IndexError, TypeError, AttributeError):
        raise LLMError(f"Response không đúng định dạng OpenAI: {str(data)[:200]}") from None
    calls = []
    for i, c in enumerate(msg.get("tool_calls") or []):
        fn = c.get("function") or {}
        raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            args = {"__unparsed__": raw}        # để harness báo "invalid arguments"
        calls.append({"id": c.get("id") or f"call_{i}", "name": fn.get("name", ""), "args": args})
    return {"content": _clean(msg.get("content")), "tool_calls": calls}


def _real_chat(messages: list, tools: list) -> dict:
    body = {"model": MODEL, "messages": messages, "temperature": 0}
    if tools:
        body["tools"] = tools
    return parse_reply(_post(body))


def complete(system: str, user: str) -> str:
    """Một lượt hỏi đáp không có tool, trả về text (dùng cho bộ phân loại ý định)."""
    reply = _real_chat([{"role": "system", "content": system}, {"role": "user", "content": user}], [])
    return reply["content"] or ""


def chat(messages: list, tools: list, fake=None) -> dict:
    if REAL:
        return _real_chat(messages, tools)
    if fake is None:
        raise RuntimeError("chế độ offline cần truyền fake=hàm(messages, tools)")
    reply = fake(messages, tools)
    return {"content": reply.get("content"), "tool_calls": list(reply.get("tool_calls") or [])}
