# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số COCO, train cố định 50 epoch, `imgsz = 640`, `batch = 8`, `freeze = 23`, `optimizer = AdamW`, `lr0 = 0.001`, `seed = 19` trên cả 3 vòng `round0`, `round1`, `round2`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh từ 3 đoạn ghi (`R04`, `R05`, `R06` — mỗi đoạn 10 ảnh); tổng 101 box gồm `car`: 80, `truck`: 10, `pedestrian`: 11.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng gợi ý phân bổ đều theo các đoạn ghi trong pool (`al.py init --seed 42`): 20 ảnh trải đều trên cả 7 đoạn ghi (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đồng thời đảm bảo các ảnh cùng đoạn ghi cách nhau ít nhất 3 giây để tập train ban đầu đa dạng bối cảnh, góc nhìn và mật độ phương tiện.
- **Quy ước tôi tự thêm khi gán nhãn:** Áp dụng chặt chẽ theo [hướng dẫn gán nhãn](docs/GUIDELINE.md) (ngưỡng chiều cao ≥ 16 px trên ảnh gốc `480 × 300`, bỏ qua xe buýt, rơ-moóc, xe đạp/xe máy, phản chiếu trên kính lái và nắp capo xe ghi hình; pickup thùng tiêu chuẩn gán `car`, xe tải/van thân kín gán `truck`). Không phát sinh quy ước ngoại lệ ngoài bảng hướng dẫn.

## 2. Kết quả từng phase

Bảng tổng hợp từ `results/summary.md` (đo trên cùng bộ test 30 ảnh, `test_sha256`: `9b8c67d9...`):

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.673 | 0.806 | 0.782 | 0.794 | 0.886 | 0.340 | 0.794 |
| round0 | 20 | 0.662 | 0.835 | 0.802 | 0.818 | 0.902 | 0.299 | 0.786 |
| round1 | 35 | 0.717 | 0.813 | 0.861 | 0.837 | 0.914 | 0.399 | 0.839 |
| round2 | 50 | 0.709 | 0.827 | 0.851 | 0.839 | 0.909 | 0.350 | 0.868 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 51 / 16 / 1 / 6 / 10 | `d19_085.jpg` (uncertainty `0.9458`, 10 box ≥ 0.05) và `d19_243.jpg` (`0.9423`, 7 box): cảnh đông xe, nhiều xe ở xa kích thước nhỏ hoặc chồng lấn khiến confidence dao động quanh ngưỡng 0.5. |
| round2 | 15 / 15 | 28 / 8 / 2 / 5 / 6 | `d19_157.jpg` (uncertainty `0.7444`, 3 box) và `d19_237.jpg` (`0.7024`, 7 box): có xe bị che khuất một phần hoặc góc nhìn khó phân biệt ranh giới `car` và `truck`, độ bất định đã giảm rõ rệt so với vòng 1. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - `baseline` đạt `mAP50 = 0.673`, `F1 = 0.794`. Ở `round0` (20 ảnh), `Precision` tăng (`0.806 → 0.835`), `Recall` tăng (`0.782 → 0.802`) và `F1` tăng lên `0.818`, nhưng `mAP50` giảm nhẹ xuống `0.662` do dữ liệu ít khiến `AP50 truck` giảm (`0.340 → 0.299`).
  - Sang `round1` (35 ảnh), `mAP50` tăng mạnh lên `0.717` (+0.044 so với baseline), `Recall` đạt `0.861`. Đến `round2` (50 ảnh), `mAP50` đạt `0.709` (+0.036 so với baseline), `Precision = 0.827` và `F1 = 0.839` (cao nhất trong các vòng).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `pedestrian` tăng đều qua các vòng active learning (`AP50: 0.794 → 0.786 → 0.839 → 0.868`, +0.074 so với baseline; `Recall` tăng từ `0.636` lên `0.727`). Nhờ bổ sung các mẫu người đi bộ trong bối cảnh thực tế của bộ dữ liệu, model ít bỏ sót hơn. `car` cũng giữ mức rất cao và ổn định (`0.886 → 0.909`, `Recall` từ `0.825` lên `0.925`).
  - **Kém nhất:** `truck` (`AP50` chỉ đạt `0.350` ở `round2`, tăng nhẹ +0.010 so với baseline `0.340` và giảm so với `round1` `0.399`; `TP = 4`, `FP = 5`, `FN = 6`). Nguyên nhân là số mẫu `truck` trong bộ test rất ít (`10` box) nên mỗi box sai ảnh hưởng lớn đến AP50, đồng thời `truck` dễ bị nhầm với `car` (nhất là pickup/SUV/van ở xa) hoặc bị kéo theo rơ-moóc.
- **Lỗi theo ID ảnh (trên `results/round2/test_predictions.csv`):**
  - **Ví dụ bỏ sót (FN):** `d19_042.jpg` — bỏ sót 1 `pedestrian` ở `(368.0, 133.0, 381.0, 165.0)` (cao 32 px, bề ngang hẹp 13 px) và 1 `truck` ở `(295.0, 140.0, 321.0, 161.0)` (cao 21 px). Giả thuyết: đối tượng ở xa, kích thước gần ngưỡng 16 px và ít tương phản với nền nên không vượt ngưỡng tin cậy hoặc bị khớp nhầm đặc trưng. Ngoài ra, ở `d19_070.jpg` bỏ sót 1 `car` ở mép phải ảnh `(326.0, 128.0, 480.0, 196.0)` do bị cắt ở biên ảnh.
  - **Ví dụ nhận nhầm (FP):** `d19_024.jpg` — model dự đoán nhầm 2 box `car` với độ tin cậy `0.79` ở `(81.2, 147.1, 114.4, 170.4)` và `0.59` ở `(39.7, 145.7, 83.2, 172.2)` đè lên đúng vị trí 2 ground truth `truck` ở xa (cao 22–26 px). Giả thuyết: ở khoảng cách xa, tỷ lệ khung hình nhỏ làm mất chi tiết thùng xe chuyên dụng nên model thiên về lớp đa số `car` (80/101 box test là `car`), gây ra đồng thời FP cho `car` và FN cho `truck`.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Vòng 0 chọn 20 ảnh rải đều tất cả 7 đoạn ghi trong pool (`R01`–`R03`, `R07`–`R10`) để phủ rộng bối cảnh. Ngược lại, `round1` và `round2` do model chọn theo điểm bất định lại tập trung vào các đoạn ghi khó có nhiều xe chồng lấn hoặc ánh sáng/góc nhìn nhập nhằng (như `R07` chiếm 5/15 ảnh ở `round1`; `R03` và `R08` mỗi đoạn 4/15 ảnh ở `round2`, không lấy ảnh nào từ `R02`). Mức độ bất định của các ảnh được chọn cũng giảm dần từ `~0.92–0.95` (cuối `round0`) xuống `~0.70–0.74` (cuối `round1`).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả như thế nào?**
  - 30 ảnh từ chỉ 3 đoạn ghi (`R04`, `R05`, `R06`) có tính tương quan theo thời gian và bối cảnh tuyến đường khá cao, chưa đại diện hết điều kiện ánh sáng/thời tiết khác nhau.
  - Số lượng nhãn giữa các lớp mất cân bằng mạnh (`car`: 80, `pedestrian`: 11, `truck`: 10): chỉ cần thay đổi 1–2 dự đoán ở lớp `truck` hoặc `pedestrian` đã làm `AP50` và `mAP50` dao động đáng kể (ví dụ `mAP50` giảm nhẹ từ `0.717` ở `round1` xuống `0.709` ở `round2` chủ yếu do `AP50 truck` thay đổi trên tập chỉ 10 box).
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **vòng 2** (50 ảnh train) vì đã hoàn thành đủ 2 vòng active learning theo yêu cầu, độ bất định trên pool đã giảm rõ rệt và `F1` đạt đỉnh `0.839` (trong khi `mAP50` bắt đầu chững lại ở `0.709`–`0.717` với chỉ `freeze=23`).
  - Nếu có thêm 2 giờ, tôi sẽ: (1) thực hiện tiếp vòng 3 ưu tiên kiểm tra các trường hợp `truck` ở xa dễ nhầm `car` và người đi bộ bị che một phần; (2) mở rộng bộ test thêm ảnh từ nhiều đoạn ghi khác để tăng số mẫu `truck` và `pedestrian`; (3) thử nghiệm unfreeze một phần backbone hoặc điều chỉnh augmentation/ngưỡng kích thước nhỏ để cải thiện nhận diện vật ở xa (20–30 px).
