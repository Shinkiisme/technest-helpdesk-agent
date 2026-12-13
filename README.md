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
  regex) chạy offline. Khi truyền vào một hàm LLM, model được yêu cầu trả JSON rồi Pydantic
  kiểm tra; JSON sai schema thì quay về bộ luật.

## Tính năng 2: hai tool chỉ đọc trên dữ liệu giả JSON

- Dữ liệu giả: `data/orders.json` (3 đơn hàng) và `data/inventory.json` (5 sản phẩm, tồn
  kho theo chi nhánh Quận 1, Thủ Đức và kho online).
- `helpdesk/tools.py`:
  - `lookup_order(order_id, phone=None)`: tra trạng thái đơn. Nếu khách đưa SĐT mà không
    khớp với đơn thì trả lỗi, không lộ thông tin đơn.
  - `check_inventory(product)`: tra tồn kho theo tên (không phân biệt dấu, hoa thường)
    hoặc SKU.
- Mỗi tool có một model Pydantic cho tham số (`LookupOrderArgs`, `CheckInventoryArgs`).
  JSON schema gửi cho model được sinh từ chính các model này, nên schema và phần kiểm tra
  không bao giờ lệch nhau. Tool không raise lỗi mà trả `{"error": ...}` để vòng lặp đưa lỗi
  lại cho model như một observation.
