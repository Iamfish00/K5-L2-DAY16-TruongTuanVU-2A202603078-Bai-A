# Báo cáo Day 16 – Đề A: Tìm ảnh có người nhỏ bị bỏ sót

**Mã nhóm:** 2A202603078 · **Ngày:** 30/11/2026  
**Dữ liệu:** 500 ảnh COCO 2017 validation · **Mô hình:** YOLOv8n pretrained, chạy CPU.

## Vấn đề và nghiên cứu

Nguồn tham khảo tổng hợp và cách áp dụng: [docs/REFERENCES.md](../docs/REFERENCES.md).

Mục tiêu là tìm ảnh có người nhỏ bị detector bỏ sót, hiệu quả hơn chọn ngẫu nhiên với cùng ngân sách kiểm tra 20 ảnh. Giả thuyết: ảnh có nhiều dự đoán người nhỏ nhưng độ tin cậy thấp có khả năng chứa lỗi mục tiêu.

Tài liệu [Ultralytics Predict](https://docs.ultralytics.com/modes/predict/) mô tả cách lấy tọa độ và confidence của dự đoán, được dùng để xây dựng điểm ảnh mà không đọc nhãn pool. Chọn [YOLOv8n](https://docs.ultralytics.com/models/yolov8/) vì có trọng số sẵn và chạy được trên CPU.

Quy ước của thử nghiệm:

- **Người nhỏ:** khung người cao dưới 32 px trên ảnh gốc; không xét vùng crowd. Đây là quy ước theo chiều cao, không phải COCO small theo diện tích.
- **Bỏ sót:** khung GT không ghép được với dự đoán người confidence ≥ 0,30 tại IoU ≥ 0,50. Ghép một-một, ưu tiên IoU cao.
- **Ảnh có lỗi:** chứa ít nhất một người nhỏ bị bỏ sót; mỗi ảnh chỉ tính một lần.

Cách đề xuất chạy detector ở confidence 0,05, rồi tính:

```text
Điểm ảnh = tổng (1 − confidence)
           của khung dự đoán người cao < 32 px
           và có 0,05 ≤ confidence < 0,30.
```

Chọn 20 ảnh điểm cao nhất; hòa điểm phân xử theo sample_id. Đối chứng chọn 20 ảnh ngẫu nhiên không hoàn lại từ cùng pool, seed 16. Hai danh sách được chốt trước khi dùng nhãn để xác minh.

## Dữ liệu và quyền sử dụng

Tải 500 ảnh COCO validation bằng FiftyOne, seed 16. Dữ liệu có cả ảnh dễ, ảnh đông người và người nhỏ/xa, kèm nhãn phục vụ kiểm chứng.

| Tập | Số ảnh | Mục đích |
|---|---:|---|
| Dev | 100 | Giữ riêng, chưa dùng tối ưu tham số |
| Pool | 240 | Hai phương pháp cùng chọn ảnh |
| Excluded | 160 | Loại theo quy tắc sàng lọc giấy phép |

Chỉ nhận ảnh có metadata giấy phép COCO ID 1, 2, 4, 5 cho lab cục bộ phi thương mại. Các ID đã dùng ở lần thử 100 ảnh cũ không vào pool mới; lưu tại [prior_split_100.json](../evidence/prior_split_100.json). Chia theo ảnh, chưa bảo đảm độc lập theo cảnh. Nguồn, quyền và checksum từng mẫu nằm trong [data_manifest.csv](../data_manifest.csv).

GT bổ sung phủ đủ **38 ảnh khác nhau của hai danh sách**, cộng **3 ảnh dev dễ**. Cả 41 ảnh đã được xác nhận kiểm tra hoàn tất theo thông báo của người nộp ngày 30/11/2026; GT giữ tên người kiểm theo phân công và cơ sở xác nhận. Nhãn gồm phần kế thừa COCO và phần được rà soát, hiệu chỉnh. Nhãn này được rà soát sau kết quả cũ nên không phải test độc lập hoặc gán nhãn làm mù. Nguồn khung và vùng chưa chắc chắn được lưu trong [annotations.json](../evidence/gt_review/annotations.json).

Theo [điều khoản COCO](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm), nhãn theo CC BY 4.0; ảnh có giấy phép riêng. Ba ảnh minh họa đã đối chiếu tác giả/giấy phép Flickr, chia sẻ theo CC BY 2.0, có thêm khung và mã hóa lại JPEG. Ghi công tại [ATTRIBUTION.md](../evidence/ATTRIBUTION.md). Ảnh khác chưa duyệt chia sẻ giữ cục bộ, trong đó ảnh coco-000000342128 có điều khoản Flickr hiện tại khác metadata COCO. Mã và trọng số tuân theo [giấy phép Ultralytics](https://www.ultralytics.com/license); trọng số không nằm trong bộ nộp.

## Cài đặt và chạy lại

| Cấu hình | Giá trị |
|---|---|
| Môi trường | Windows, Python 3.12.10, CPU |
| Thư viện | FiftyOne 1.22.1; Ultralytics 8.4.222; PyTorch 2.15.0; Pillow 13.0.0 |
| Mô hình / ảnh suy luận | yolov8n.pt / imgsz=640 |
| Confidence tín hiệu / chấp nhận | 0,05 / 0,30 |
| NMS IoU / IoU đối chiếu | 0,70 / 0,50 |
| Seed / K | 16 / 20 |

Pipeline: **tải dữ liệu → sàng lọc/chia tập → suy luận → chốt lựa chọn → kiểm nhãn GT → khóa GT → pre-label mới → đối chiếu và phân tích lỗi**. Cấu hình và mã băm trọng số tại [lab.json](../configs/lab.json), [environment.json](../outputs/environment.json).

Cài phụ thuộc trên môi trường Python riêng:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Lần chạy gốc dùng `scripts/download_data.py`, sau đó `scripts/lab.py prepare`, `predict`, `select`, `verify` theo thứ tự. Không chạy prepare/predict đè lên lần đã khóa. Hướng dẫn GT và thao tác gán khung ở [đây](../GUIDE.md).

Chạy lại đối chiếu GT hiện tại:

```powershell
.\.venv\Scripts\python.exe scripts/gt_pipeline.py prelabel
.\.venv\Scripts\python.exe scripts/gt_pipeline.py evaluate
.\.venv\Scripts\python.exe scripts/check_submission.py
```

Toàn bộ 41 ảnh đã duyệt nên đánh giá không cần cờ `--allow-reviewed`. Nếu sửa GT, phải duyệt, khóa và suy luận lại. Chỉ cần kiểm tra bộ minh chứng có sẵn thì chạy `python scripts/check_submission.py`.

## Đối chứng và kết quả

Hai phương pháp cùng chọn K=20 từ pool 240 ảnh; giao nhau 2 ảnh nên có 38 ảnh khác nhau. Không dùng nhãn để tính điểm. Kết quả theo hai bộ nhãn được báo tách biệt:

| Phương pháp | Nhãn COCO gốc | GT đã rà soát | Tỷ lệ theo GT rà soát |
|---|---:|---:|---:|
| Ngẫu nhiên | 2/20 | 2/20 | 10% |
| Đề xuất | 17/20 | 17/20 | 85% |

Chênh lệch **+75 điểm phần trăm**, tìm thêm 15 ảnh có lỗi với cùng 20 ảnh kiểm tra trong lần chạy này. Đây là tỷ lệ ảnh có lỗi trong danh sách chọn, không phải mức cải thiện recall của mô hình.

Bằng chứng: [kết quả COCO](../evidence/results.csv), [kết quả GT rà soát](../evidence/gt_review/reviewed_results.csv), [hai danh sách](../evidence/gt_review/reviewed_selected.csv), [phân tích từng ảnh](../evidence/gt_review/error_analysis.csv). Trên 41 ảnh GT có 87 khung người nhỏ, 78 khung không ghép được; không suy rộng số đếm này cho toàn bộ 500 ảnh.

### Ba ảnh minh họa thực tế

Mỗi hình gồm bốn ô: **ảnh gốc → GT đã rà soát → pre-label YOLO → đối chiếu**. Xanh dương = GT; xanh lá = dự đoán confidence ≥ 0,30; đỏ = người nhỏ bỏ sót; cam = người không nhỏ bỏ sót. Các hình dùng GT mới nhất đã khóa trước lượt suy luận bổ sung.

![Người nhỏ bị bỏ sót trong cảnh xe buýt](images/coco-000000284725.jpg)

**coco-000000284725:** GT đã kiểm có 13 người nhỏ, cả 13 không ghép được với dự đoán đạt ngưỡng. Người xa hoặc chỉ lộ một phần gây khó quan sát. Ảnh: [An FC Bus — bfishadow](https://www.flickr.com/photos/bfishadow/9766932005/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).

![Người nhỏ trong cảnh giao thông](images/coco-000000210273.jpg)

**coco-000000210273:** GT đã kiểm có 12 người nhỏ, cả 12 bị bỏ sót. Các yếu tố nghi ngờ là kích thước nhỏ, xa và che khuất. Ảnh: [Wuhan | Bussirong — toehk](https://www.flickr.com/photos/toehk/5336041838/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).

![Ca chọn sai trong cảnh bóng chày](images/coco-000000151480.jpg)

**coco-000000151480:** điểm proposed cao nhưng không có người nhỏ dưới 32 px theo nhãn đang xét, nên là ca chọn sai cho lỗi mục tiêu. GT rà soát có 30 người chưa ghép được, đều không thuộc nhóm người nhỏ. Ảnh: [Rookies carry the pink backpack — sillygwailo](https://www.flickr.com/photos/sillygwailo/6054578485/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).

<details>
<summary>Danh sách đầy đủ 41 ảnh GT và trạng thái kiểm tra</summary>

| STT | Mẫu | Vai trò | Độ khó | Người phụ trách | Người đã duyệt | Trạng thái | Người nhỏ / bỏ sót nhỏ |
|---:|---|---|---|---|---|---|---:|
| 1 | coco-000000002261 | Ảnh được chọn | Khó | Võ Nguyễn Thành Phát – 2A202603195 | Võ Nguyễn Thành Phát – 2A202603195 | Đã duyệt | 0 / 0 |
| 2 | coco-000000002299 | Ảnh được chọn | Khó | Phạm Trọng Hiện – 2A202603218 | Phạm Trọng Hiện – 2A202603218 | Đã duyệt | 0 / 0 |
| 3 | coco-000000050638 | Đối chiếu dev | Dễ | Hà Thanh Tùng – 2A202603036 | Hà Thanh Tùng – 2A202603036 | Đã duyệt | 0 / 0 |
| 4 | coco-000000085682 | Ảnh được chọn | Khó | Phạm Trọng Hiện – 2A202603218 | Phạm Trọng Hiện – 2A202603218 | Đã duyệt | 4 / 2 |
| 5 | coco-000000117744 | Đối chiếu dev | Dễ | Phạm Trọng Hiện – 2A202603218 | Phạm Trọng Hiện – 2A202603218 | Đã duyệt | 0 / 0 |
| 6 | coco-000000128654 | Đối chiếu dev | Dễ | Võ Nguyễn Thành Phát – 2A202603195 | Võ Nguyễn Thành Phát – 2A202603195 | Đã duyệt | 0 / 0 |
| 7 | coco-000000146831 | Ảnh được chọn | Dễ | Hà Thanh Tùng – 2A202603036 | Hà Thanh Tùng – 2A202603036 | Đã duyệt | 0 / 0 |
| 8 | coco-000000151480 | Ảnh được chọn | Khó | Đặng Minh Huy – 2A202603162 | Đặng Minh Huy – 2A202603162 | Đã duyệt | 0 / 0 |
| 9 | coco-000000153229 | Ảnh được chọn | Khó | Hà Thanh Tùng – 2A202603036 | Hà Thanh Tùng – 2A202603036 | Đã duyệt | 0 / 0 |
| 10 | coco-000000163117 | Ảnh được chọn | Khó | Hà Thanh Tùng – 2A202603036 | Hà Thanh Tùng – 2A202603036 | Đã duyệt | 1 / 1 |
| 11 | coco-000000170191 | Ảnh được chọn | Dễ | Võ Nguyễn Thành Phát – 2A202603195 | Võ Nguyễn Thành Phát – 2A202603195 | Đã duyệt | 0 / 0 |
| 12 | coco-000000185292 | Ảnh được chọn | Khó | Đặng Minh Huy – 2A202603162 | Đặng Minh Huy – 2A202603162 | Đã duyệt | 0 / 0 |
| 13 | coco-000000192964 | Ảnh được chọn | Khó | Trương Tuấn Vũ – 2A202603078 | Trương Tuấn Vũ – 2A202603078 | Đã duyệt | 0 / 0 |
| 14 | coco-000000199055 | Ảnh được chọn | Dễ | Trương Tuấn Vũ – 2A202603078 | Trương Tuấn Vũ – 2A202603078 | Đã duyệt | 0 / 0 |
| 15 | coco-000000207844 | Ảnh được chọn | Khó | Phạm Trọng Hiện – 2A202603218 | Phạm Trọng Hiện – 2A202603218 | Đã duyệt | 7 / 7 |
| 16 | coco-000000210273 | Ảnh được chọn | Khó | Trương Tuấn Vũ – 2A202603078 | Trương Tuấn Vũ – 2A202603078 | Đã duyệt | 12 / 12 |
| 17 | coco-000000220858 | Ảnh được chọn | Khó | Đặng Minh Huy – 2A202603162 | Đặng Minh Huy – 2A202603162 | Đã duyệt | 5 / 4 |
| 18 | coco-000000243204 | Ảnh được chọn | Khó | Trương Tuấn Vũ – 2A202603078 | Trương Tuấn Vũ – 2A202603078 | Đã duyệt | 0 / 0 |
| 19 | coco-000000246308 | Ảnh được chọn | Dễ | Hà Thanh Tùng – 2A202603036 | Hà Thanh Tùng – 2A202603036 | Đã duyệt | 0 / 0 |
| 20 | coco-000000249219 | Ảnh được chọn | Khó | Trương Tuấn Vũ – 2A202603078 | Trương Tuấn Vũ – 2A202603078 | Đã duyệt | 0 / 0 |
| 21 | coco-000000274687 | Ảnh được chọn | Dễ | Võ Nguyễn Thành Phát – 2A202603195 | Võ Nguyễn Thành Phát – 2A202603195 | Đã duyệt | 0 / 0 |
| 22 | coco-000000284725 | Ảnh được chọn | Khó | Hà Thanh Tùng – 2A202603036 | Hà Thanh Tùng – 2A202603036 | Đã duyệt | 13 / 13 |
| 23 | coco-000000297343 | Ảnh được chọn | Dễ | Trương Tuấn Vũ – 2A202603078 | Trương Tuấn Vũ – 2A202603078 | Đã duyệt | 0 / 0 |
| 24 | coco-000000308328 | Ảnh được chọn | Dễ | Trương Tuấn Vũ – 2A202603078 | Trương Tuấn Vũ – 2A202603078 | Đã duyệt | 0 / 0 |
| 25 | coco-000000309655 | Ảnh được chọn | Khó | Phạm Trọng Hiện – 2A202603218 | Phạm Trọng Hiện – 2A202603218 | Đã duyệt | 0 / 0 |
| 26 | coco-000000342128 | Ảnh được chọn | Khó | Phạm Trọng Hiện – 2A202603218 | Phạm Trọng Hiện – 2A202603218 | Đã duyệt | 2 / 2 |
| 27 | coco-000000342397 | Ảnh được chọn | Khó | Phạm Trọng Hiện – 2A202603218 | Phạm Trọng Hiện – 2A202603218 | Đã duyệt | 3 / 2 |
| 28 | coco-000000382088 | Ảnh được chọn | Dễ | Hà Thanh Tùng – 2A202603036 | Hà Thanh Tùng – 2A202603036 | Đã duyệt | 0 / 0 |
| 29 | coco-000000389451 | Ảnh được chọn | Khó | Đặng Minh Huy – 2A202603162 | Đặng Minh Huy – 2A202603162 | Đã duyệt | 12 / 9 |
| 30 | coco-000000402433 | Ảnh được chọn | Dễ | Đặng Minh Huy – 2A202603162 | Đặng Minh Huy – 2A202603162 | Đã duyệt | 0 / 0 |
| 31 | coco-000000421757 | Ảnh được chọn | Khó | Hà Thanh Tùng – 2A202603036 | Hà Thanh Tùng – 2A202603036 | Đã duyệt | 2 / 2 |
| 32 | coco-000000423617 | Ảnh được chọn | Khó | Đặng Minh Huy – 2A202603162 | Đặng Minh Huy – 2A202603162 | Đã duyệt | 4 / 4 |
| 33 | coco-000000428454 | Ảnh được chọn | Dễ | Đặng Minh Huy – 2A202603162 | Đặng Minh Huy – 2A202603162 | Đã duyệt | 0 / 0 |
| 34 | coco-000000446206 | Ảnh được chọn | Khó | Đặng Minh Huy – 2A202603162 | Đặng Minh Huy – 2A202603162 | Đã duyệt | 4 / 4 |
| 35 | coco-000000475484 | Ảnh được chọn | Khó | Võ Nguyễn Thành Phát – 2A202603195 | Võ Nguyễn Thành Phát – 2A202603195 | Đã duyệt | 3 / 3 |
| 36 | coco-000000505573 | Ảnh được chọn | Dễ | Võ Nguyễn Thành Phát – 2A202603195 | Võ Nguyễn Thành Phát – 2A202603195 | Đã duyệt | 0 / 0 |
| 37 | coco-000000515445 | Ảnh được chọn | Khó | Trương Tuấn Vũ – 2A202603078 | Trương Tuấn Vũ – 2A202603078 | Đã duyệt | 1 / 1 |
| 38 | coco-000000527528 | Ảnh được chọn | Khó | Võ Nguyễn Thành Phát – 2A202603195 | Võ Nguyễn Thành Phát – 2A202603195 | Đã duyệt | 2 / 2 |
| 39 | coco-000000538067 | Ảnh được chọn | Khó | Phạm Trọng Hiện – 2A202603218 | Phạm Trọng Hiện – 2A202603218 | Đã duyệt | 3 / 1 |
| 40 | coco-000000549930 | Ảnh được chọn | Khó | Võ Nguyễn Thành Phát – 2A202603195 | Võ Nguyễn Thành Phát – 2A202603195 | Đã duyệt | 5 / 5 |
| 41 | coco-000000577932 | Ảnh được chọn | Khó | Hà Thanh Tùng – 2A202603036 | Hà Thanh Tùng – 2A202603036 | Đã duyệt | 4 / 4 |

</details>

## Phân tích lỗi và bước tiếp theo

Trong 20 ảnh proposed có 3 ảnh không chứa lỗi mục tiêu theo nhãn. Tổng điểm có thể ưu tiên ảnh đông người hoặc nhiều dự đoán nhiễu; người bị bỏ sót hoàn toàn ở ngưỡng 0,05 lại có thể không tạo tín hiệu. Nhỏ/xa, che khuất và tương phản thấp là yếu tố nghi ngờ theo quan sát, chưa chứng minh quan hệ nhân quả.

Giới hạn: một seed, cỡ mẫu nhỏ, nhãn còn vùng bất định, IoU nhạy với khung nhỏ và chưa kiểm soát độc lập theo cảnh. Bước tiếp theo là thử chuẩn hóa điểm trên dev, kiểm nhãn kỹ hơn và đánh giá trên pool mới chưa xem nhãn với nhiều seed. Không chỉnh phương pháp theo pool đã mở rồi coi đó là thử nghiệm ban đầu.

## Phân công và trạng thái

### Phân công thành viên

| STT | Họ và tên | Mã học viên | Ảnh bổ sung phụ trách | Công việc | Trạng thái |
|---:|---|---|---:|---|---|
| 1 | Phạm Trọng Hiện | 2A202603218 | 7 | Kiểm tra và hiệu chỉnh GT | Hoàn tất |
| 2 | Hà Thanh Tùng | 2A202603036 | 7 | Kiểm tra và hiệu chỉnh GT | Hoàn tất |
| 3 | Đặng Minh Huy | 2A202603162 | 7 | Kiểm tra và hiệu chỉnh GT | Hoàn tất |
| 4 | Trương Tuấn Vũ | 2A202603078 | 7 | Kiểm tra và hiệu chỉnh GT | Hoàn tất |
| 5 | Võ Nguyễn Thành Phát | 2A202603195 | 7 | Kiểm tra và hiệu chỉnh GT | Hoàn tất |
| | **Tổng** | **5 thành viên** | **35** | | |

Phân công 35 ảnh bổ sung dùng seed 16, chi tiết tại [assignments.csv](../evidence/gt_review/assignments.csv). Sáu ảnh kiểm trước đó được ghi riêng trong GT. Người nộp xác nhận nhóm đã hoàn tất kiểm tra toàn bộ 41 ảnh ngày **30/11/2026**.

### Trạng thái bài làm

| Hạng mục | Trạng thái / minh chứng |
|---|---|
| GT | 41/41 ảnh đã duyệt, có thông tin người kiểm |
| Pipeline và đánh giá | Đã chạy và kiểm tra tính nhất quán đạt; [technical_check.json](../evidence/technical_check.json) |
| Báo cáo và ảnh minh họa | Đã hoàn thiện trong thư mục submission |
| Trạng thái submission.json | `completed` cho phần kỹ thuật và báo cáo |

