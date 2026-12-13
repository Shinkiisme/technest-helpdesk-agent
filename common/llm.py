"""Helper gọi LLM, cùng giao diện với common/llm.py của khoá học (s1_03, s1_04 import từ đây).

  chat(messages, tools, fake=fn) -> {"content": str | None, "tool_calls": [{"id", "name", "args"}]}
  assistant_msg(reply), tool_msg(call_id, result), tool_results(messages), tool_schema(...)
  mode(), MODEL, REAL

Mặc định chạy offline: `chat` gọi hàm `fake(messages, tools)` do từng demo tự viết, nên kết quả
cố định và không cần API key. Thêm `--real` vào dòng lệnh để gọi model thật qua API kiểu OpenAI
(OpenRouter hoặc OpenAI), đọc key từ file .env:

  OPENROUTER_API_KEY=...   (hoặc OPENAI_API_KEY=...)
  OPENAI_BASE_URL=...      (tuỳ chọn; mặc định https://openrouter.ai/api/v1 khi dùng OpenRouter)
  MODEL=openai/gpt-4o-mini (tuỳ chọn)

File này viết lại theo giao diện mà s1_03/s1_04 dùng (file gốc của khoá không có trong repo),
chỉ dùng thư viện chuẩn của Python.
"""
import json
import os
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

MODEL = os.environ.get("MODEL", "openai/gpt-4o-mini")
TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "60"))


def mode() -> str:
    return f"real ({MODEL})" if REAL else "fake (offline, deterministic)"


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


def _real_chat(messages: list, tools: list) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("--real cần OPENROUTER_API_KEY hoặc OPENAI_API_KEY trong .env")
    default_base = "https://openrouter.ai/api/v1" if os.environ.get("OPENROUTER_API_KEY") else "https://api.openai.com/v1"
    base = os.environ.get("OPENAI_BASE_URL", default_base).rstrip("/")
    body = {"model": MODEL, "messages": messages, "temperature": 0}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    calls = []
    for c in msg.get("tool_calls") or []:
        raw = c["function"].get("arguments") or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            args = {"__unparsed__": raw}        # để harness báo "tham số không hợp lệ"
        calls.append({"id": c["id"], "name": c["function"]["name"], "args": args})
    return {"content": msg.get("content"), "tool_calls": calls}


def chat(messages: list, tools: list, fake=None) -> dict:
    if REAL:
        return _real_chat(messages, tools)
    if fake is None:
        raise RuntimeError("chế độ offline cần truyền fake=hàm(messages, tools)")
    reply = fake(messages, tools)
    return {"content": reply.get("content"), "tool_calls": list(reply.get("tool_calls") or [])}
