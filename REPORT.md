# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho mọi vòng. Cấu hình: 50 epoch, imgsz 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test · car 74, truck 11, pedestrian 4 (tổng 89 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng danh sách gợi ý của `al.py init --seed 42` (từ d19_002 đến d19_278), trải đều các đoạn ghi, hai ảnh cùng đoạn cách nhau ≥ 3 giây. 20 ảnh đến từ 7 đoạn ghi (R01, R02, R03, R07, R08, R09, R10). Nhãn vòng 0: car 28, truck 11, pedestrian 5. Tôi giữ nguyên danh sách vì ảnh đã đủ đa dạng: có đường phố, đường lớn, cảnh ngược sáng, xe đỗ dọc đường và ngã tư. Danh sách có đủ cả 3 lớp, các ảnh không bị trùng nhau, nên tôi không cần đổi ảnh nào.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - RV / motorhome gán `truck` (test d19_272; round1 d19_085, d19_192). Lý do: guideline không nhắc tới RV, nhưng xe cồng kềnh, cao và to gần như xe tải nên tôi xếp vào `truck` và áp dụng nhất quán cho mọi ảnh có RV.
  - Xe trắng bị cắt ở mép trái d19_113 (round1) gán `truck`. Lý do: bánh xe to hơn hẳn bánh xe con và phần mũi xe có dáng của xe tải, nên dù chỉ thấy một phần, tôi vẫn xếp vào `truck`.
  - Người bị che một phần: box chỉ ôm phần thấy, không kéo xuống chân bị che (round0 d19_249). Lý do: chỉ vẽ phần nhìn thấy rõ thì box mới chính xác; nếu đoán phần bị che thì dễ vẽ sai.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.655 | 0.765 | 0.843 | 0.802 | 0.918 | 0.602 | 0.444 |
| round0 | 20 | 0.692 | 0.760 | 0.820 | 0.789 | 0.935 | 0.663 | 0.479 |
| round1 | 35 | 0.632 | 0.765 | 0.876 | 0.817 | 0.939 | 0.531 | 0.427 |
| round2 | 50 | 0.668 | 0.784 | 0.899 | 0.838 | 0.951 | 0.627 | 0.425 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 46 / 8 / 7 / 7 / 15 | d19_093 (0,977), d19_117 (0,941), d19_151 (0,927) · Ảnh có nhiều xe nhỏ ở xa và xe đỗ xếp chồng lên nhau thành dãy. Có ca khó phân biệt lớp: xe bán tải (pickup, như ở d19_151) nên là `car` hay `truck`. Một số xe bị cắt ở mép ảnh nên model chỉ thấy một phần. |
| round2 | 15 / 15 | 36 / 3 / 0 / 8 / 6 | d19_207 (0,840), d19_015 (0,769), d19_271 (0,752) · Ánh sáng khó: bóng râm, hoàng hôn và ngược sáng làm hình xe kém rõ. Vẫn có nhiều xe nhỏ ở xa, xe đỗ chồng lên nhau và xe bị cắt ở mép ảnh (như d19_207). |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có)

  | Lớp | Baseline | Round2 (sau train) | Chênh lệch |
  |---|---:|---:|---:|
  | car | 0.918 | 0.951 | +0.033 |
  | truck | 0.602 | 0.627 | +0.025 |
  | pedestrian | 0.444 | 0.425 | −0.019 |
  | mAP50 | 0.655 | 0.668 | +0.013 |

  Nhìn chung model cải thiện so với baseline nhưng không đồng đều giữa các lớp: car và truck tăng, còn pedestrian giảm. Dữ liệu bổ sung có hiệu quả nhưng chưa giúp cải thiện tất cả các lớp.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?
  - **car** cải thiện nhiều nhất (+0.033). Tập train có 122 box car (28 + 52 + 42), nên model có nhiều mẫu để học đặc trưng của ô tô.
  - **truck** chỉ tăng nhẹ (+0.025). Model vẫn nhầm với các xe có hình dáng tương tự như RV và xe buýt.
  - **pedestrian** kém nhất (−0.019). Tập train chỉ có 13 box pedestrian (5 + 3 + 5), ít hơn car khoảng 9,4 lần. Sự mất cân bằng dữ liệu khiến model chưa học đủ đặc trưng của người đi bộ.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - **Bỏ sót · d19_272 (model round2):** 2 xe RV gán `truck` (x 0–58 và x 340–382) không được phát hiện; RV thứ ba (x 60–124) bị đoán thành `car` (conf 0,42). Giả thuyết: tập train có rất ít RV. RV vừa giống ô tô về hình dáng, vừa giống xe tải về kích thước, nên model nhận ra đó là phương tiện nhưng khó chọn đúng lớp.
  - **Nhận nhầm · d19_084 (model round2):** xe buýt lớn ở giữa ảnh (không gán theo guideline) bị đoán là `truck` (conf 0,40). Giả thuyết: tập train không có lớp bus, nên model học rằng xe to, thân cao và vuông thường là `truck`, và xếp luôn xe buýt vào lớp này.
  - **Nhận xét chung:** cả hai lỗi cho thấy dữ liệu train chưa đủ đa dạng và hệ thống lớp còn thiếu (không có lớp cho RV, bus). Model phát hiện được phương tiện nhưng phân loại sai vì thiếu ví dụ đại diện hoặc thiếu lớp tương ứng.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?

  | | Vòng 0 (tôi chọn) | Round1 (model chọn) | Round2 (model chọn) |
  |---|---:|---:|---:|
  | Box trung bình / ảnh | 2.2 | 4.5 | 3.1 |
  | Ảnh trống | 4 / 20 | 0 / 15 | 2 / 15 |

  - **Nội dung ảnh:** ảnh model chọn có nhiều đối tượng hơn và nhiều ca khó hơn: xe ở xa, xe bị che khuất, pickup khó phân lớp và ánh sáng không tốt.
  - **Cách chọn:** ở vòng 0, tôi dùng danh sách gợi ý (seed 42) và giữ lại vì đã đủ đa dạng tình huống. Model thì chọn theo độ bất định, tức là ưu tiên những ảnh nó chưa tự tin khi dự đoán.
  - **Ưu và nhược điểm:** ảnh model chọn giúp model học thêm những trường hợp trước đó nhận diện chưa tốt, và ít ảnh trống hơn. Tuy nhiên, cách chọn này không đảm bảo cân bằng giữa các lớp: Round2 không có box truck nào và chỉ có 5 box pedestrian.
  - **Kết luận:** để model tự chọn ảnh giúp tập trung vào ca khó, nhưng vẫn nên kết hợp chọn thủ công để giữ sự đa dạng và cân bằng lớp trong tập train.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test nhỏ, chỉ có 4 box pedestrian và 11 box truck, nên AP của hai lớp này dễ biến động khi lệch 1–2 box. mAP50 cũng không tăng đều qua các vòng (0.692 → 0.632 → 0.668), nên chưa thể kết luận chắc chắn thêm ảnh luôn làm model tốt hơn. Ngoài ra, nhãn test ở d19_253 sót 3 người đi bộ và 1 xe, khiến một số dự đoán đúng của model bị tính là FP. Tôi giữ nguyên bộ test đã chốt để các vòng được so sánh công bằng, nhưng vì vậy kết quả chưa phản ánh đầy đủ khả năng của model.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở Round 2 (vòng bắt buộc cuối) do giới hạn thời gian; danh sách ảnh cho Round 3 đã có trong `selections/round3.txt`. Nếu có thêm hai giờ, tôi sẽ: (1) gán thêm ảnh có pedestrian và truck để cân bằng lớp; (2) thống nhất quy ước gán nhãn cho bus và RV; (3) train Round 3 và đánh giá lại; (4) chuẩn bị một bộ test mới lớn hơn, chốt trước khi train, thay vì sửa bộ test hiện tại.
