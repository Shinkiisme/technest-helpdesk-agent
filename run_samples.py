"""Chạy 3 câu hỏi mẫu qua agent và ghi toàn bộ output vào runs/buoi1.txt.

Run:  python run_samples.py           (offline, model giả)
      python run_samples.py --real    (model thật từ .env)
"""
from pathlib import Path

from common.llm import mode
from helpdesk.agent import HarnessConfig, StopReason, run

SAMPLES = [
    "Đơn TN1024 của mình giao tới đâu rồi? SĐT 0901234567",          # tra đơn hàng
    "Shop còn tai nghe AirBuds Pro không ạ?",                          # tra tồn kho
    "Kiểm tra giúp mình đơn TN9999 với, sđt 0912345678",               # đơn không tồn tại -> bộ phát hiện lặp
]
CONFIG = HarnessConfig(max_steps=6, max_repeats=2, max_tool_errors=3)
OUT = Path(__file__).resolve().parent / "runs" / "buoi1.txt"


def main():
    lines = []

    def log(line=""):
        print(line)
        lines.append(line)

    llm_failed = False

    log("TechNest Helpdesk Agent - Lab Buổi 1")
    log(f"mode: {mode()}")
    log(f"harness: {CONFIG.model_dump_json()}")
    for i, q in enumerate(SAMPLES, 1):
        log("")
        log("=" * 78)
        log(f"[{i}] Khách: {q}")
        r = run(q, CONFIG, log=log)
        log(f"=> stop_reason: {r.stop_reason.value} | steps: {r.steps} | handed_off: {r.handed_off}")
        log(f"=> Trả lời: {r.answer}")
        llm_failed |= r.stop_reason == StopReason.LLM_ERROR or any("model lỗi" in t for t in r.trace)
    if llm_failed:
        raise SystemExit("\nModel thật bị lỗi: giữ nguyên runs/buoi1.txt, không ghi đè bằng log lỗi.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nĐã ghi {OUT.relative_to(Path(__file__).resolve().parent)}")


if __name__ == "__main__":
    main()
