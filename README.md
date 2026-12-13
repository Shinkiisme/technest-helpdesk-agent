# Helpdesk Agent tối thiểu — Lab Buổi 1

Bài lab buổi 1 khóa "Kỹ thuật xây dựng hệ thống Agentic AI": dựng một helpdesk agent nhỏ
cho một doanh nghiệp hư cấu, có phân loại ý định, hai tool đọc dữ liệu giả và một vòng lặp
agent có ngân sách bước cùng bộ phát hiện lặp.

## Doanh nghiệp hư cấu: TechNest

**TechNest** là một cửa hàng online bán phụ kiện điện thoại và laptop (tai nghe, sạc, cáp,
ốp lưng, bàn phím, chuột...) ở TP.HCM, giao hàng toàn quốc và có 2 chi nhánh nhận hàng tại
Quận 1 và Thủ Đức. Mã đơn hàng có dạng `TN` + 4 chữ số, ví dụ `TN1024`.

## 5 loại yêu cầu khách hay gửi

| # | Loại yêu cầu | Ý định (`intent`) | Ví dụ tin nhắn của khách |
|---|--------------|-------------------|--------------------------|
| 1 | Tra cứu trạng thái đơn hàng | `order_status` | "Đơn TN1024 của mình giao tới đâu rồi?" |
| 2 | Hỏi còn hàng / tồn kho sản phẩm | `stock_check` | "Shop còn tai nghe AirBuds Pro không?" |
| 3 | Đổi trả, hoàn tiền | `return_refund` | "Sạc mình nhận bị lỗi, muốn đổi cái khác" |
| 4 | Đổi địa chỉ / số điện thoại / thời gian giao hàng | `change_delivery` | "Cho mình đổi địa chỉ giao đơn TN1031 sang Thủ Đức" |
| 5 | Bảo hành, khiếu nại chất lượng | `warranty` | "Bàn phím mua tháng trước bị liệt phím, bảo hành sao?" |

Tin nhắn không thuộc 5 loại trên được gán `other` và chuyển cho nhân viên.

## Tính năng 1: phân loại ý định

- `helpdesk/schemas.py`: schema Pydantic `IntentClassification` với 3 trường `intent`,
  `order_id`, `phone`. `order_id` phải đúng dạng `TN` + 4 chữ số, `phone` được chuẩn hoá
  về dạng `0xxxxxxxxx` (nhận cả `+84...`, có dấu cách hoặc dấu chấm).
- `helpdesk/classifier.py`: `classify(text, llm=None)`. Mặc định dùng bộ luật (từ khoá +
  regex) chạy offline; tin nhắn có mã đơn mà không rõ ý định khác được coi là `order_status`. Khi truyền vào một hàm LLM, model được yêu cầu trả JSON rồi Pydantic
  kiểm tra; JSON sai schema thì quay về bộ luật.

## Tính năng 2: hai tool chỉ đọc trên dữ liệu giả JSON

- Dữ liệu giả: `data/orders.json` (3 đơn hàng) và `data/inventory.json` (5 sản phẩm, tồn
  kho theo chi nhánh Quận 1, Thủ Đức và kho online).
- `helpdesk/tools.py`:
  - `lookup_order(order_id, phone=None)`: tra trạng thái đơn. Thiếu SĐT đặt hàng hoặc SĐT
    không khớp thì trả lỗi, không lộ thông tin đơn.
  - `check_inventory(product)`: tra tồn kho theo tên (không phân biệt dấu, hoa thường)
    hoặc SKU, so theo từ nguyên vẹn.
- Mỗi tool có một model Pydantic cho tham số (`LookupOrderArgs`, `CheckInventoryArgs`).
  JSON schema gửi cho model được sinh từ chính các model này, nên schema và phần kiểm tra
  không bao giờ lệch nhau. Tool không raise lỗi mà trả `{"error": ...}` để vòng lặp đưa lỗi
  lại cho model như một observation.

## Vòng lặp agent: ngân sách bước + bộ phát hiện lặp

`helpdesk/agent.py` dựng theo hai demo của khoá:

- **s1_03** (vòng lặp tự viết): mỗi bước dựng context, model chọn hành động, harness chạy
  tool, thêm observation vào `messages`, rồi kiểm tra điều kiện dừng.
- **s1_04** (điều kiện dừng do harness kiểm tra): bộ phát hiện lặp đếm khoá
  `tên tool + JSON tham số đã sort key`; vượt `max_repeats` thì dừng và chuyển nhân viên.

Harness kiểm tra 5 điều kiện dừng, model không tự quyết được:

| Điều kiện | Khi nào | Kết quả |
|-----------|---------|---------|
| `final_answer` | model trả lời, không gọi tool | trả câu trả lời |
| `budget_exhausted` | dùng hết `max_steps` lần gọi model (mặc định 6) | chuyển nhân viên, không bịa câu trả lời |
| `loop_detected` | cùng tool + cùng tham số bị gọi quá `max_repeats` lần (mặc định 2) | chuyển nhân viên |
| `too_many_errors` | `max_tool_errors` observation lỗi liên tiếp (mặc định 3) | chuyển nhân viên |
| `llm_error` | gọi model bị lỗi (401, 429, mất mạng...) hoặc model trả câu trả lời rỗng | chuyển nhân viên, in rõ lý do |

Ba giới hạn `max_steps`, `max_repeats`, `max_tool_errors` phải từ 1 trở lên (`max_repeats=None`, hoặc
`--max-repeats 0`, là tắt bộ phát hiện lặp). Câu trả lời cho đổi trả, đổi giao hàng, bảo hành và
`other` có `handed_off=True` vì việc xử lý thật là của nhân viên.

**Xác minh SĐT:** muốn tra đơn, khách phải ghi SĐT đặt hàng trong tin nhắn. Harness chỉ lấy số từ
tin nhắn đó, model không bịa, bỏ hay đổi được.

Lớp bảo vệ trước khi chạy tool (đều trả về observation có cấu trúc, agent không bị sập):

- Tên tool lạ: `{"error": "unknown tool ..."}` kèm danh sách tool hợp lệ.
- Tham số sai schema Pydantic: `{"error": "invalid arguments", "details": [...]}`.
- Tool ném exception: `{"error": "tool crashed: ..."}`.
- Bộ phát hiện lặp đếm trên tham số **đã chuẩn hoá**, nên `tn1024` và `TN1024` là cùng một lời gọi (không phân biệt hoa thường).

Phân loại ý định (tính năng 1) chạy trước vòng lặp, kết quả đã qua Pydantic được đưa vào
context cho model.

### `common/llm.py`

s1_03 và s1_04 import `common.llm` của khoá. File gốc gọi OpenRouter/OpenAI qua thư viện `openai`, còn
bài này dùng FIT-AI, nên repo có bản `common/llm.py` viết lại, chỉ dùng thư viện chuẩn, **cùng giao diện**
phần hai demo cần (`chat`, `assistant_msg`, `tool_msg`, `tool_results`, `tool_schema`, `mode`, `MODEL`,
`REAL`). s1_03 và s1_04 chạy offline trên bản này cho kết quả như trên bản gốc (chỉ khác dòng in chế độ):

- Mặc định chạy offline: `chat(..., fake=fake_model)` gọi model giả, kết quả cố định, không
  cần API key. Giống s1_04, model giả "không bỏ cuộc": tool báo lỗi thì nó gọi lại y hệt,
  để thấy harness phải tự dừng nó.
- Thêm `--real` để gọi model thật qua dịch vụ FIT-AI của khoa (xem mục bên dưới).

### Chạy thử

```bash
python -m venv .venv && source .venv/bin/activate   # cần Python 3.9+; Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m helpdesk.agent "Đơn TN1024 của mình giao tới đâu rồi? SĐT 0901234567"
python -m helpdesk.agent "Kiểm tra giúp mình đơn TN9999, sđt 0912345678" --max-repeats 0   # tắt bộ phát hiện lặp
python -m helpdesk.agent "Shop còn tai nghe AirBuds Pro không?" --real      # model thật
```

## Chạy với model thật: dịch vụ FIT-AI

`--real` gọi dịch vụ FIT-AI của khoa, API tương thích OpenAI:

| Biến môi trường | Mặc định | Ghi chú |
|-----------------|----------|---------|
| `FITAI_API_KEY` | (không có) | bắt buộc, chỉ đọc từ môi trường hoặc `.env`, không bao giờ commit |
| `FITAI_BASE_URL` | `https://api-fit.hcmus.edu.vn/v1` | |
| `MODEL` | `Qwen-27B` | |
| `LLM_TIMEOUT_S` | `60` | thời gian chờ mỗi request |

Cài đặt:

```bash
cp .env.example .env        # rồi điền FITAI_API_KEY vào .env (.env đã nằm trong .gitignore)
# hoặc: export FITAI_API_KEY=...        (PowerShell: $env:FITAI_API_KEY="...")
python -m helpdesk.agent "Đơn TN1024 giao tới đâu rồi? SĐT 0901234567" --real
python run_samples.py --real            # ghi đè runs/buoi1.txt; nếu model lỗi thì giữ file cũ
```

Ở chế độ `--real`, bộ phân loại ý định cũng hỏi model (trả JSON, Pydantic kiểm tra) và quay về
bộ luật nếu model trả sai schema hoặc bị lỗi. Phần `<think>...</think>` mà model Qwen có thể
trả kèm được bỏ đi. Các request chạy tuần tự, không bao giờ song song.

Lỗi thường gặp (harness dừng với `llm_error` và in lời giải thích, không bịa câu trả lời):

- **401**: key sai, hết hạn, đã bị đổi (rotate) hoặc bị thu hồi. Lấy key mới rồi đặt lại `FITAI_API_KEY`.
- **429**: hết ngân sách gọi model trong ngày, hoặc vượt giới hạn 4 request song song. Chờ rồi chạy
  lại, đừng chạy nhiều tiến trình cùng lúc.
- **404**: sai base URL hoặc tên model.

## Test

```bash
python -m unittest discover -s tests -t . -v
```

46 test cho schema, bộ phân loại, hai tool, các lớp bảo vệ, cả 5 điều kiện dừng và phần gọi
FIT-AI (server được giả lập, nên không gọi mạng và không cần API key).

## 3 câu hỏi mẫu: `runs/buoi1.txt`

```bash
python run_samples.py          # chạy offline, ghi đè runs/buoi1.txt
```

| # | Câu hỏi | Kết quả |
|---|---------|---------|
| 1 | "Đơn TN1024 của mình giao tới đâu rồi? SĐT 0901234567" | gọi `lookup_order`, trả lời sau 2 bước (`final_answer`) |
| 2 | "Shop còn tai nghe AirBuds Pro không ạ?" | gọi `check_inventory`, trả lời sau 2 bước (`final_answer`) |
| 3 | "Kiểm tra giúp mình đơn TN9999 với, sđt 0912345678" | đơn không tồn tại, model giả gọi lại y hệt; bộ phát hiện lặp dừng ở bước 3 (`loop_detected`) và chuyển nhân viên, thay vì đốt hết 6 bước |

`runs/buoi1.txt` hiện được tạo ở chế độ offline (model giả, kết quả cố định). Chạy
`python run_samples.py --real` để tạo lại bằng model Qwen-27B của FIT-AI.

## Cấu trúc

```
common/llm.py          helper gọi LLM, cùng giao diện với helper của khoá
helpdesk/schemas.py    schema Pydantic phân loại ý định (tính năng 1)
helpdesk/classifier.py bộ phân loại: luật offline, LLM tuỳ chọn
helpdesk/tools.py      2 tool chỉ đọc + schema tham số (tính năng 2)
helpdesk/agent.py      vòng lặp agent, điều kiện dừng, bộ phát hiện lặp
data/*.json            dữ liệu giả
run_samples.py         chạy 3 câu hỏi mẫu -> runs/buoi1.txt
tests/                 unittest
```
