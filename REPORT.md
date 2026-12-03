# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số COCO, giữ nguyên qua tất cả các vòng với cấu hình `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`).
- **Số ảnh test và số box theo từng lớp:** `30` ảnh test (`labels/test.xml`, SHA-256 `547f4e5496d6cf74c36512e1f71b72f53f17d619ae5b670b5f34fba60488fd9b`) gồm tổng cộng `102` box: `car: 86`, `truck: 5`, `pedestrian: 11`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `python tools/al.py init --seed 42` để lấy ngẫu nhiên có phân tầng `20` ảnh từ `258` ảnh trong `data/pool/images/`, trải đều qua các đoạn ghi và đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập train ban đầu đa dạng bối cảnh đường, ánh sáng và mật độ phương tiện, tránh hiện tượng trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn:** Áp dụng chặt chẽ `docs/GUIDELINE.md` (chỉ gán vật có chiều cao >= 16 px trên ảnh 480x300, bỏ xe buýt, bỏ bóng phản chiếu trên kính lái/capo). Các ảnh không có đối tượng đạt ngưỡng >= 16 px (ví dụ `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg` trong bộ test) vẫn được đánh dấu **Đã duyệt** với `0` box.

## 2. Kết quả từng phase

Bảng tổng hợp từ `results/summary.md`:

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng IoU 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.572 | 0.786 | 0.755 | 0.770 | 0.851 | 0.191 | 0.674 |
| round0 | 20 | 0.680 | 0.833 | 0.784 | 0.808 | 0.898 | 0.524 | 0.618 |
| round1 | 35 | 0.715 | 0.830 | 0.814 | 0.822 | 0.896 | 0.577 | 0.673 |
| round2 | 50 | 0.770 | 0.853 | 0.853 | 0.853 | 0.906 | 0.710 | 0.693 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 44 / 17 / 1 / 10 / 7 | `d19_085.jpg` (uncertainty `0.9572`, `11` box `conf >= 0.05`): cảnh ngã tư nhiều xe ở xa, xe bị che khuất một phần ở hai bên và người đi bộ qua đường nên nhiều box có độ tin cậy quanh `0.5`. |
| round2 | 15 / 15 | 35 / 8 / 2 / 4 / 4 | `d19_093.jpg` (uncertainty `0.7459`, `8` box `conf >= 0.05`): có xe buýt cỡ lớn (dễ phân vân với `truck`), dãy xe đỗ xa bên trái và các xe phía trước ở khoảng cách xa. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với `baseline` (`mAP50 = 0.572`, `Precision = 0.786`, `Recall = 0.755`, `F1 = 0.770`), sau 3 vòng train (tổng `50` ảnh), model `round2` tăng đều ở mọi chỉ số lên `mAP50 = 0.770` (+0.198), `Precision = 0.853`, `Recall = 0.853`, `F1 = 0.853`. Cả 3 lớp đều vượt baseline: `car` từ `0.851` lên `0.906`, `truck` từ `0.191` lên `0.710`, và `pedestrian` từ `0.674` lên `0.693`.
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - **Cải thiện nhiều nhất:** `truck` (AP50 tăng từ `0.191` ở `baseline` lên `0.710` ở `round2`, tức +0.519). Nguyên nhân là trong COCO gốc, `truck` dễ nhầm với `car` (pickup/van) hoặc xe buýt ở góc nhìn đường phố bộ dữ liệu này; khi có thêm nhãn chuẩn từ `round0` (`8` box), `round1` (`10` box) và `round2` (`3` box), đầu phát hiện học rõ hơn ranh giới `car` vs `truck` (FP của `truck` giảm từ `12` ở `baseline` xuống còn `3` ở `round2`).
  - **Cải thiện ít nhất / thấp nhất:** `pedestrian` (AP50 chỉ tăng nhẹ từ `0.674` lên `0.693`, `Recall = 0.545`, `FN = 5/11`). Nguyên nhân là số mẫu `pedestrian` trong tập train rất ít (`round0`: `5`, `round1`: `3`, `round2`: `4` box) và người đi bộ thường nhỏ, mảnh, dễ lẫn vào bóng cây hoặc cột bên đường.
- **Lỗi theo ID ảnh (trên kết quả `round2`):**
  - **Ví dụ bỏ sót (FN):** `d19_042.jpg` — bỏ sót nhãn `pedestrian` tại `[368, 131, 380, 165]` (cao `34` px). *Giả thuyết:* người đi bộ đứng bên phải dưới bóng râm tán cây gần biển báo `STOP`, trang phục tối màu có độ tương phản thấp với nền bóng cây nên model không vượt qua ngưỡng phát hiện.
  - **Ví dụ nhận nhầm (FP):** `d19_068.jpg` — nhận nhầm `car` với `conf = 0.891` tại `[222, 155, 240, 171]` (ảnh test có `0` box GT). *Giả thuyết:* xe chạy ở làn giữa khá xa, kích thước box dự đoán cao đúng `16` px nên nằm ngay ranh giới ngưỡng `16 px`; khi gán nhãn thủ công xe này quá nhỏ/xa nên bị loại, còn model vẫn bắt được do đặc trưng xe con rõ ràng trên nền đường trống.
- **Ảnh model chọn khác gì so với ảnh tự chọn ở vòng 0:** Ảnh vòng 0 (`seed 42`) phân bố đều các đoạn ghi nên có cả nhiều ảnh đường thoáng ít vật thể; ngược lại, ảnh model chọn cho `round1` và `round2` tập trung vào các khung hình đông đúc, có xe bị che khuất, vật thể ở xa, hoặc có xe buýt/xe tải dễ gây nhầm lớp (độ bất định giảm dần từ `0.9572` ở top `round1` xuống `0.7459` ở top `round2`, đồng thời số box phải sửa/thêm/xóa ở `round2` giảm mạnh so với `round1`).

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:** Số lượng ảnh test nhỏ (`30` ảnh) và chỉ lấy từ `3` đoạn ghi nên độ đa dạng bối cảnh (thời tiết, ban đêm, mật độ người đi bộ) bị hạn chế. Đặc biệt lớp `truck` chỉ có `5` box và `pedestrian` chỉ có `11` box trong toàn bộ test: chỉ cần thay đổi đúng/sai `1–2` box là AP50 và Recall biến động rất mạnh, nên chỉ số chỉ phản ánh xu hướng chứ chưa đại diện tổng quát ngoài thực tế.
- **Vòng dừng và hướng cải thiện nếu có thêm hai giờ:** Tôi dừng ở `round2` (đủ `50` ảnh train theo yêu cầu lab). Nếu có thêm 2 giờ, tôi sẽ: (1) tiếp tục chạy `round3` và ưu tiên bổ sung thêm ảnh chứa `pedestrian` và `truck` từ pool để cân bằng lớp thiểu số; (2) rà lại các trường hợp ranh giới `16 px` như `d19_068.jpg` để đảm bảo nhất quán tuyệt đối giữa nhãn test và nhãn train; (3) thử nghiệm tăng độ phân giải `imgsz` hoặc unfreeze thêm các lớp gần đầu phát hiện (trên nhánh thí nghiệm riêng) để cải thiện phát hiện người đi bộ nhỏ dưới bóng râm.
