# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (weight COCO); cả ba vòng train đều dùng cùng weight và cấu hình 50 epoch, ảnh 640 px, batch 8, `freeze=23`, AdamW, seed huấn luyện 19.
- **Số ảnh test và số box theo từng lớp**: 30 ảnh, gồm 77 `car`, 3 `truck`, 9 `pedestrian` (tổng 89 box). `labels/test.sha256` khớp nội dung `labels/test.xml`: `41b5f3e2435427ce59ae6aed8837e02f9a59321883ec2892c22a7c708144b5b9`. Lịch sử Git ghi nhận commit chốt test trước các commit nhãn Round 0–2.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: `selections/round0.txt` có đúng 20 ID hợp lệ: `d19_002`, `d19_007`, `d19_028`, `d19_039`, `d19_047`, `d19_056`, `d19_064`, `d19_116`, `d19_137`, `d19_155`, `d19_156`, `d19_165`, `d19_180`, `d19_195`, `d19_197`, `d19_234`, `d19_235`, `d19_247`, `d19_249`, `d19_278` (đuôi `.jpg`). Git ghi nhận danh sách được thêm ở commit Round 0 và không có thay đổi tiếp theo. Repo không lưu seed đã dùng hay lý do cá nhân chọn/giữ danh sách; vì vậy tôi không thể xác nhận seed (không mặc định đó là seed 42) hoặc tự bổ sung lý do. Theo `tools/al.py`, lệnh gợi ý Round 0 trải ảnh theo các đoạn ghi và loại ảnh cách nhau dưới 3 giây, nhưng không có bằng chứng đủ để khẳng định danh sách hiện tại được tạo bằng lệnh đó.
- **Quy ước tôi tự thêm khi gán nhãn**: N/A — không tìm thấy quy ước riêng nào được ghi lại; báo cáo này chỉ có thể xác nhận quy tắc trong guideline: ba lớp `car`, `truck`, `pedestrian`; box ôm phần nhìn thấy, không đoán phần bị che; chỉ gán box cao từ 16 px trên ảnh gốc 480 × 300. Xe pickup thông thường thuộc `car`, còn xe chở hàng/chuyên dụng thuộc `truck`; người đứng, đi hoặc chạy ngoài xe thuộc `pedestrian`. Xe buýt, xe đạp, xe máy và rơ-moóc không gán. Khi bị che một phần, chỉ gán nếu còn nhận ra lớp; không tính bóng đổ.

| Tập nhãn | Ảnh | Car | Truck | Pedestrian | Tổng box |
|---|---:|---:|---:|---:|---:|
| Test | 30 | 77 | 3 | 9 | 89 |
| Round 0 | 20 | 29 | 5 | 2 | 36 |
| Round 1 | 15 | 58 | 3 | 1 | 62 |
| Round 2 | 15 | 32 | 0 | 5 | 37 |
| Train tích lũy | 50 | 119 | 8 | 8 | 135 |

## 2. Kết quả từng phase

Bảng dưới đây đối chiếu `results/summary.md` với `metrics.json` của từng phase. Cả bốn phase có cùng 30 ảnh test và cùng SHA-256 bộ test nêu trên. Baseline là YOLO26n với weight COCO, chưa train trên ảnh của lab; Round 0, 1, 2 lần lượt train trên 20, 35 và 50 ảnh tích lũy.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.628 | 0.755 | 0.831 | 0.791 | 0.877 | 0.237 | 0.769 |
| round0 | 20 | 0.804 | 0.851 | 0.640 | 0.731 | 0.859 | 0.917 | 0.636 |
| round1 | 35 | 0.866 | 0.851 | 0.899 | 0.874 | 0.945 | 0.867 | 0.786 |
| round2 | 50 | 0.858 | 0.860 | 0.899 | 0.879 | 0.949 | 0.810 | 0.815 |

## 3. Từng vòng active learning

Các danh sách Round 1 và Round 2 đều có 15 ảnh, và XML có đủ 15 ảnh đã duyệt ở mỗi vòng. Thống kê sửa nhãn dưới đây lấy từ `labels/roundN.edits.json`; kết quả đối chiếu cho thấy chúng khớp nhãn pre-label và nhãn sau duyệt.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 1 / 0 / 5 / 1 | `d19_093.jpg` — uncertainty 0.8983, là ảnh được chọn cho Round 1 trong `results/round0/scores.csv`; điểm ảnh cao theo độ bất định dự đoán. |
| round2 | 15 / 15 | 31 / 1 / 0 / 5 / 0 | `d19_230.jpg` — uncertainty 0.7080, là ảnh được chọn cho Round 2 trong `results/round1/scores.csv`; điểm cao hơn các ảnh còn lại được chọn sau lọc. |

Theo `tools/core.py`, độ bất định một box là `1 − |2c − 1|`, lớn nhất khi confidence gần 0,5. Điểm ảnh là trung bình của tối đa ba box bất định nhất, chia cho ba; ảnh không có box dự đoán được gán điểm 0,5 và mỗi vòng chỉ có thể chọn tối đa hai ảnh như vậy. Bộ chọn xếp hạng theo điểm rồi loại ảnh đã gán, ảnh cách ảnh đã chọn dưới 3 giây trong cùng đoạn ghi và ảnh gần như trùng hình. Vì vậy, danh sách Round 1/2 là lựa chọn theo điểm model có lọc, không phải lấy nguyên các ảnh đứng đầu chưa qua điều kiện này. Danh sách Round 0 được tạo trước theo quy trình chọn ban đầu; seed và lý do cá nhân không được lưu nên không thể so sánh động cơ lựa chọn chi tiết hơn.

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: mAP50 tăng từ 0.628 lên 0.858 ở Round 2, tức tăng 0.230 (23,0 điểm phần trăm). Round 1 đạt cao nhất, 0.866; sang Round 2 giảm 0.008 (0,8 điểm phần trăm), nên kết quả không tăng đều qua mọi vòng. So với Round 1, Round 2 có Precision tăng 0.851 → 0.860 (+0.009), Recall giữ ở 0.899, F1 tăng 0.874 → 0.879 (+0.005), AP50 `car` tăng 0.945 → 0.949 (+0.004), `pedestrian` tăng 0.786 → 0.815 (+0.029), nhưng `truck` giảm 0.867 → 0.810 (−0.057). Trung bình ba AP theo lớp vì vậy giảm nhẹ dù hai lớp tăng. Dữ kiện train cho thấy Round 2 không thêm box `truck`; train tích lũy có 119 `car`, 8 `truck`, 8 `pedestrian`, trong khi test chỉ có 3 box `truck`. Đây là mất cân bằng và số mẫu test `truck` rất nhỏ, nên AP lớp này có thể nhạy với từng dự đoán. Đây là giới hạn có thể ảnh hưởng độ ổn định, không đủ bằng chứng để kết luận nó là nguyên nhân chắc chắn của mức giảm AP50 `truck`.
- Lớp cải thiện rõ nhất từ Round 1 sang Round 2 là `pedestrian` theo AP50 (+0.029), tiếp đến `car` (+0.004); `truck` giảm nhiều nhất (−0.057). Từ baseline đến Round 0, mAP50 tăng nhưng Recall giảm (0.831 → 0.640) và Round 0 AP50 `pedestrian` thấp hơn baseline (0.769 → 0.636). Số liệu này cho thấy thêm dữ liệu có ích tổng thể nhưng không bảo đảm mọi lớp và chỉ số đều tăng ở mỗi vòng.
- **Lỗi theo ID ảnh**:
  - Bỏ sót: trong `labels/test.xml`, `d19_035.jpg` có một box `car` tại `(186,149)–(205,165)`, cao đúng 16 px. `results/round2/test_predictions.csv` không có dự đoán nào cho ảnh này; vì vậy box test là FN ở ngưỡng đánh giá. Ảnh gốc cho thấy xe nhỏ ở xa. Một giả thuyết là kích thước vật thể sát ngưỡng làm việc phát hiện khó hơn; đây là giả thuyết, không phải nguyên nhân đã được kiểm chứng.
  - Nhận nhầm theo phép đo: ở `d19_024.jpg`, Round 2 có dự đoán `car` confidence 0.8875, box `(407.9,144.7)–(480,173)`. Box này không có box `car` trong XML test đạt IoU 0.50 nên evaluator tính là FP. `preview.jpg` hiển thị box dự đoán màu đỏ ở mép phải, không có box nhãn xanh tương ứng. Khi xem ảnh gốc, tôi thấy một xe tối màu tại vị trí đó; do vậy đây có thể là thiếu box trong nhãn test thay vì mô hình nhận nhầm một vật không phải xe. Cần kiểm tra nhãn bằng quy trình gán nhãn nếu muốn phân biệt hai khả năng, không thể kết luận chỉ từ metrics.
- **Quy tắc đối chiếu box**: evaluator ghép dự đoán với box ground truth cùng lớp theo IoU cao nhất chưa ghép, yêu cầu IoU ≥ 0.50. Precision, Recall và F1 dùng dự đoán confidence ≥ 0.25; AP50 xếp hạng dự đoán theo confidence và còn tính cả dự đoán dưới 0.25. Các ví dụ FN/FP trên được đối chiếu theo đúng quy tắc đó, không chỉ dựa vào màu box trong preview.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Round 0 có 20 ảnh trong danh sách riêng `selections/round0.txt`. Round 1 và 2 có 15 ảnh mỗi vòng, do model xếp hạng uncertainty trong pool rồi lọc ảnh trùng/gần nhau; ví dụ các ID được chọn là `d19_093.jpg` cho Round 1 và `d19_230.jpg` cho Round 2. Ba danh sách không lặp ảnh theo kiểm tra của công cụ. Không có seed hay ghi chú lý do Round 0 nên tôi không thể khẳng định tiêu chí cá nhân nào khác với cơ chế model.

## 5. Giới hạn

- Bộ test có 30 ảnh từ ba đoạn ghi `R04`, `R05`, `R06` (mỗi đoạn 10 ảnh), nên số lượng và độ đa dạng cảnh còn hạn chế; các ảnh cùng đoạn có thể tương quan. Chỉ có 3 box `truck` trong test, trong khi tập train tích lũy mất cân bằng rõ rệt. Vì vậy, kết quả AP50 là bằng chứng trên bộ test cố định của bài lab, không nên xem là ước lượng chắc chắn cho các bối cảnh giao thông khác.
- Tôi dừng sau Round 2 vì đây là hai vòng active learning bắt buộc của bài. Dù kết quả Round 2 có gợi ý danh sách cho vòng tiếp theo, tôi không gán nhãn hoặc huấn luyện Round 3; vòng tự chọn này không thuộc phần bắt buộc của lab. Nếu có thêm hai giờ, tôi sẽ kiểm tra lại các trường hợp FP/FN có khả năng thiếu nhãn và thử thêm một vòng trên ảnh pool đã chọn, đồng thời giữ nguyên bộ test để so sánh nhất quán.

`models/final.pt` có cùng SHA-256 với `results/round2/model.pt` và khớp `model_sha256` trong `results/round2/metrics.json` (`441c37e6fc35dd72e14afbac0e2c0d43e998cf1c22e3a75695bbac00b659e886`); vì vậy weight cuối là model của Round 2.
