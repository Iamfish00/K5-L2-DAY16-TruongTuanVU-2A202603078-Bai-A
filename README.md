# Báo cáo kết quả Day 16 – Đề A

**Mã nhóm:** 2A202603078 · **Ngày:** 30/11/2026
**Bài toán:** Tìm ảnh có người nhỏ bị mô hình YOLOv8n bỏ sót.

**Bản đầy đủ (mã chạy, cấu hình, minh chứng đã chốt):** [tree fd9d372](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/tree/fd9d37263965732fca15f3922d05e3de52a24c48) · [Hướng dẫn chi tiết](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/GUIDE.md)

## 0. Danh mục tệp nộp

| Yêu cầu | Nơi nằm trong bản nộp này |
|---|---|
| `submission.json` | [submission.json](submission.json) — protocol, `k=20`, seed baseline, định nghĩa `target_failure` |
| `data_manifest.csv` | [data_manifest.csv](data_manifest.csv) — 500 dòng, đủ `source_name`/`license_ref`/`rights_status`/`share_allowed` |
| `evidence/selected.csv` | [evidence/selected.csv](evidence/selected.csv) — 40 dòng, rank 1..20 riêng từng method, `verified` chỉ `true`/`false` |
| Báo cáo | Chính tài liệu này (`README.md`), mục 1–6 |
| Notebook / code | Không kèm trong thư mục gọn; toàn bộ `scripts/`, `configs/`, `requirements.txt` và minh chứng trung gian ở [bản chốt fd9d372](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/tree/fd9d37263965732fca15f3922d05e3de52a24c48) |

## 1. Vấn đề và nghiên cứu

Mục tiêu là tìm thêm ảnh có người nhỏ bị YOLOv8n bỏ sót để ưu tiên ngân sách kiểm tra nhãn. Đơn vị đánh giá là ảnh; mô hình dùng trọng số pretrained và không được huấn luyện lại.

**Giả thuyết thử nghiệm:** ảnh có nhiều dự đoán người nhỏ với confidence thấp có khả năng chứa lỗi bỏ sót người nhỏ cao hơn ảnh được chọn ngẫu nhiên. Đây là giả thuyết của phương pháp, không phải kết luận có sẵn từ tài liệu.

Phương pháp thu các dự đoán người ở confidence từ 0,05. Với mỗi ảnh, cộng `(1 − confidence)` cho các khung cao dưới 32 px trên ảnh gốc và có confidence từ 0,05 đến dưới 0,30. Chọn 20 ảnh có tổng điểm cao nhất; nếu hòa điểm, xếp theo `sample_id` tăng dần. Cách này tận dụng tín hiệu sẵn có của detector để ưu tiên ảnh cần kiểm tra.

Tài liệu kỹ thuật được dùng trong project gồm [Ultralytics Predict](https://docs.ultralytics.com/modes/predict/) cho cấu hình suy luận và đầu ra khung/confidence, [YOLOv8](https://docs.ultralytics.com/models/yolov8/) cho mô hình, và [FiftyOne COCO 2017](https://docs.voxel51.com/dataset_zoo/datasets/coco_2017.html) cho cách lấy dữ liệu. Chi tiết nguồn và phạm vi áp dụng ở [REFERENCES.md](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/docs/REFERENCES.md); quy trình ở [METHOD.md](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/docs/METHOD.md).

Confidence được dùng như điểm mô hình, không coi là xác suất đã hiệu chuẩn. Người nhỏ trong bài được định nghĩa theo **chiều cao khung dưới 32 px**, khác định nghĩa COCO small theo diện tích.

## 2. Dữ liệu và quyền sử dụng

| Nội dung | Kết quả thực hiện |
|---|---|
| Nguồn | COCO 2017 validation |
| Tổng số ảnh | 500 |
| Dev / pool / excluded | 100 / 240 / 160 |
| Số ảnh mỗi phương pháp chọn | 20 |
| Số ảnh khác nhau trong hai danh sách | 38; hai danh sách trùng 2 ảnh |
| Bộ GT bổ sung | 41 ảnh: 38 ảnh được chọn và 3 ảnh dev dễ đối chiếu |
| Trạng thái kiểm GT | 41/41 ảnh `approved`, căn cứ là xác nhận hoàn tất của người nộp ngày 30/11/2026 (tự khai; chưa có duyệt chéo — xem 4.2) |
| Ảnh được phép công bố | 3/500 (`share_allowed=yes`); 336 ảnh dev/pool vẫn `review`, 1 ảnh `no`, 160 ảnh excluded ngoài thử nghiệm |

GT gồm nhãn kế thừa COCO và phần được rà soát, hiệu chỉnh. Bộ GT bổ sung được rà soát sau thử nghiệm chọn ảnh ban đầu, không phải test độc lập. Ảnh minh họa đã kiểm quyền sử dụng và có [ghi công](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/evidence/ATTRIBUTION.md).


COCO 2017 validation được chọn vì có ảnh, nhãn người và metadata nguồn để thực hiện đối chứng có thể kiểm tra lại. Tập dev tách khỏi pool; các ảnh đã xem trong lượt cũ được giữ ngoài pool mới. Việc chia tập ở mức ảnh, chưa xác định được nhóm cảnh liên quan (`group_id=unknown`), nên chưa bảo đảm độc lập theo cảnh.

Nguồn, giấy phép, mục đích dùng và trạng thái quyền từng mẫu được ghi ở [data_manifest.csv](data_manifest.csv). Quyền nhãn COCO, ảnh gốc và mã/trọng số Ultralytics được phân biệt tại [REFERENCES.md](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/docs/REFERENCES.md). Ảnh đủ điều kiện vào dev/pool là ảnh có `license` thuộc `{1, 2, 4, 5}` theo metadata COCO; **160 ảnh không đạt tiêu chí này bị đưa thẳng vào `excluded`** (`rights_status=review`, `approved_use=pending rights review`) và không tham gia chọn ảnh hay xác minh.

Ngày 30/11/2026, người nộp xác nhận nhóm đã hoàn tất kiểm thủ công quyền sử dụng ảnh trong thử nghiệm; manifest ghi đúng căn cứ đó ở `rights_checked_by` cho 340 ảnh dev/pool và giữ lại căn cứ tự động trước đó. **Chỉ 3/340 ảnh có `share_allowed=yes`** (ba ảnh minh họa, CC BY 2.0, có ghi công); **336 ảnh vẫn `review`** và **1 ảnh `no`**. Ảnh `review`/`no` chỉ dùng phân tích cục bộ, không phân phối lại. Cụ thể `coco-000000342128` (hạng 4 của đề xuất) có `license_ref` by-nc-nd theo Flickr oEmbed hiện tại, khác `license` ID 4 trong metadata COCO lịch sử, nên bị chặn chia sẻ phái sinh; ảnh vẫn nằm trong pool vì tiêu chí nhắm vào quyền dùng phi thương mại, không phải quyền công bố.

## 3. Cài đặt và chạy lại

Môi trường đã ghi nhận: Python 3.12.10; Ultralytics 8.4.222; torch 2.15.0; Pillow 13.0.0. Danh sách cài đặt ở [requirements.txt](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/requirements.txt), thông tin môi trường và hash trọng số ở [environment.json](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/outputs/environment.json).

Mở bản đầy đủ trong một thư mục riêng để chạy các lệnh của phần này:

```powershell
git clone https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A.git day16-a-full
git -C day16-a-full switch --detach fd9d37263965732fca15f3922d05e3de52a24c48
Set-Location day16-a-full
```

Kiểm tra bằng chứng đã lưu dùng được với Python hiện có. Để chạy một lượt mới trên Windows, tạo thư mục chứa mã và cấu hình từ bản đầy đủ ở trên, sau đó chạy với Python 3.12:

```powershell
git archive --format=zip --output=../day16-a-new-run.zip HEAD scripts configs requirements.txt submission.json evidence/prior_split_100.json
Expand-Archive -LiteralPath ../day16-a-new-run.zip -DestinationPath ../day16-a-new-run
Set-Location ../day16-a-new-run
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python scripts/download_data.py
& $python scripts/lab.py prepare
& $python scripts/lab.py predict
& $python scripts/lab.py select
& $python scripts/lab.py verify
```

Cấu hình ở [lab.json](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/configs/lab.json): `yolov8n.pt`, CPU, `imgsz=640`, confidence thu tín hiệu `0,05`, confidence xác minh `0,30`, NMS IoU `0,70`, IoU ghép GT `0,50`, chiều cao người nhỏ `<32 px`, `K=20`, seed `16`. NMS IoU lọc các dự đoán chồng nhau; IoU ghép GT dùng để xác minh bỏ sót.

Lượt thử mới khóa danh sách trước khi mở nhãn để xác minh. Đối với GT bổ sung đã duyệt, chạy `scripts/gt_pipeline.py prelabel` → `evaluate` → `scripts/finalize_evidence.py`; cần có ảnh nguồn và trọng số để chạy các bước này. Hướng dẫn đầy đủ ở [GUIDE.md](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/GUIDE.md).

Bước có thể dùng khi demo phần kiểm tra bằng chứng, không cần chạy detector:

```powershell
python scripts/check_submission.py
```

**Tình trạng kiểm tra lại ngày 30/11/2026:** đã sửa cách tính hash JSON dùng chung cho các bước chọn ảnh, xác minh, GT và tạo minh họa. Xuống dòng LF/CRLF được chuẩn hóa về CRLF để tương thích hash đã chốt; thay đổi nội dung thật vẫn làm hash thay đổi. Checksum ảnh và trọng số giữ nguyên cách tính theo từng byte. Ba kiểm thử hồi quy (`python -B scripts/test_hashes.py`) đã đạt; chạy lại `python -B scripts/check_submission.py` trên bản hiện tại trả về `passed`, lưu tại [technical_check.json](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/evidence/technical_check.json). Bản thư mục hiện tại không có ảnh nguồn nên số ảnh được kiểm checksum tại lượt này là 0; không chạy lại detector.

## 4. Đối chứng và kết quả

Ảnh có lỗi mục tiêu khi có ít nhất một khung người cao dưới 32 px trên ảnh gốc không ghép được với dự đoán đạt confidence 0,30 và IoU 0,50. Hai phương pháp cùng chọn 20 ảnh từ pool 240 ảnh; mô hình không được huấn luyện lại.

| Phương pháp | Ảnh có lỗi theo COCO gốc | Ảnh có lỗi theo GT rà soát | Tỷ lệ theo GT rà soát |
|---|---:|---:|---:|
| Chọn ngẫu nhiên | 2/20 | 2/20 | 10% |
| Đề xuất: ưu tiên tín hiệu người nhỏ, confidence thấp | 17/20 | 17/20 | 85% |

Phương pháp đề xuất tìm thêm **15 ảnh có lỗi**, chênh **+75 điểm phần trăm** (2/20 → 17/20) với cùng ngân sách kiểm tra. Đây là hiệu quả tìm ảnh có lỗi, không phải mức cải thiện độ chính xác hoặc recall của YOLO. Kết luận dùng **chênh lệch tuyệt đối** (số ảnh, điểm phần trăm) làm con số chính; tỷ lệ 8,5× chỉ là cách diễn đạt phụ và không dùng vì cỡ mẫu nhỏ.

**Khoảng bất định** (nhị thức, Wilson 95%, n=20 mỗi phương pháp): đề xuất **17/20 = 85%**, CI **64,0%–94,8%**; ngẫu nhiên **2/20 = 10%**, CI **2,8%–30,1%**; hai khoảng không chồng nhau. Kiểm tra Fisher chính xác cho bảng 2×2 (17/3 vs 2/18) cho **p ≈ 3,4×10⁻⁶**. Đây là bất định nhị thức **trong** 20 ảnh đã chọn, chưa bao gồm bất định của lượt chọn pool và của nhãn; mỗi phương pháp mới chỉ có **một** lượt chọn nên chưa đo được phương sai giữa các lượt.

**Đối chiếu hai bộ nhãn — đọc đúng bản chất:** trên 38 ảnh được chọn, **0/38 ảnh đổi kết luận** có/không có lỗi mục tiêu khi chuyển từ nhãn COCO sang GT rà soát; **3/38 ảnh đổi số khung**, đều thuộc đề xuất: `coco-000000284725` 6→13, `coco-000000210273` 8→12, `coco-000000421757` 1→2 (số người nhỏ / số bị bỏ sót). Vì hai cột trùng nhau về kết luận, bảng trên chứng minh **kết luận không đảo chiều** khi dùng nhãn đã rà soát, chứ **không** phải một phép kiểm độc lập thứ hai.

Trên bộ 41 ảnh GT, có **87 khung người nhỏ**, trong đó **78 khung không ghép được** với dự đoán đạt ngưỡng. Số đếm này chỉ áp dụng cho bộ ảnh đã chọn và đối chiếu, không đại diện toàn bộ 500 ảnh.

Minh chứng: [kết quả COCO](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/evidence/results.csv), [kết quả GT rà soát](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/evidence/gt_review/reviewed_results.csv), [danh sách chọn](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/evidence/gt_review/reviewed_selected.csv), [kết quả từng ảnh](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/evidence/gt_review/error_analysis.csv).

### 4.1. Ảnh minh họa

Mỗi hình gồm ảnh gốc, GT, pre-label và đối chiếu. Xanh dương là GT; xanh lá là dự đoán; đỏ là người nhỏ bị bỏ sót; cam là người không nhỏ bị bỏ sót.

#### Cảnh xe buýt – coco-000000284725

![Kết quả đối chiếu cảnh xe buýt](https://raw.githubusercontent.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/fd9d37263965732fca15f3922d05e3de52a24c48/submission/images/coco-000000284725.jpg)

Có **13 người nhỏ và cả 13 bị bỏ sót** theo GT đã duyệt. Người ở xa, kích thước nhỏ và phần cơ thể bị che là các yếu tố nghi ngờ gây khó. Một dự đoán người lớn hơn trong xe không khớp với các người nhỏ này.

Ảnh: [An FC Bus — bfishadow](https://www.flickr.com/photos/bfishadow/9766932005/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Đã ghép ô và thêm khung.

#### Cảnh giao thông – coco-000000210273

![Kết quả đối chiếu cảnh giao thông](https://raw.githubusercontent.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/fd9d37263965732fca15f3922d05e3de52a24c48/submission/images/coco-000000210273.jpg)

Có **12 người nhỏ và cả 12 bị bỏ sót**. Các cá thể ở xa và có thể bị xe che khuất; ít chi tiết cơ thể làm việc nhận diện và định vị khung khó hơn. Chưa đủ bằng chứng kết luận ảnh chụp ban đêm hoặc bị nhòe chuyển động.

Ảnh: [Wuhan | Bussirong — toehk](https://www.flickr.com/photos/toehk/5336041838/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Đã ghép ô và thêm khung.

#### Ca chọn sai – coco-000000151480

![Kết quả đối chiếu cảnh bóng chày](https://raw.githubusercontent.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/fd9d37263965732fca15f3922d05e3de52a24c48/submission/images/coco-000000151480.jpg)

Ảnh có điểm đề xuất cao nhưng **không có người nhỏ dưới 32 px theo GT đang xét**, nên không có lỗi mục tiêu. Có 30 người không ghép được với dự đoán, nhưng đều không thuộc nhóm người nhỏ. Đây là ca phương pháp chọn nhầm ảnh cho mục tiêu đề A.

Ảnh: [Rookies carry the pink backpack — sillygwailo](https://www.flickr.com/photos/sillygwailo/6054578485/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Đã ghép ô và thêm khung.

### 4.2. Chi tiết 41 ảnh đã đánh giá

**Căn cứ duyệt của bộ GT rà soát (đọc trước khi dùng cột "Đã duyệt"):** `evidence/gt_review/annotations.json` ghi `approval_basis = "Group completion confirmed by submitting user in chat on 2026-11-30"` cho 35/41 ảnh; 6 ảnh còn lại ghi nguồn khác. Ở 35 ảnh có phân công, `assigned_reviewer` trùng `reviewer` **35/35**, tức người được giao là người ký duyệt — **chưa có người duyệt chéo thứ hai**. `technical_check.json` vì thế báo `visual_reviews: 0`. Toàn bộ 41 ảnh mang trạng thái `approved` là **tự khai có xác nhận**, không phải xác nhận độc lập; 11 ảnh còn cờ bất định như nêu ở mục 5.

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

## 5. Phân tích lỗi và bước tiếp theo

| Hiện tượng | Nhận xét từ kết quả |
|---|---|
| Người nhỏ hoặc ở xa | Có bỏ sót ở hai ảnh giao thông; ít pixel mô tả người là yếu tố nghi ngờ |
| Che khuất | Xe, kính hoặc người khác làm chỉ lộ một phần cơ thể, có thể gây khó phát hiện và ghép khung |
| Tối, mờ, tương phản thấp | Chỉ ghi khi có cơ sở quan sát; chưa có thử nghiệm riêng để xác nhận chúng gây ra từng lỗi |
| Chọn nhầm ảnh | 3/20 ảnh đề xuất không có lỗi mục tiêu; tổng điểm có thể cao do nhiều tín hiệu nhiễu |
| Bỏ sót hoàn toàn | Người không tạo tín hiệu ở confidence 0,05 có thể không được phương pháp ưu tiên |

Kết quả dựa trên một seed và số ảnh kiểm tra nhỏ; còn vùng nhãn bất định, IoU nhạy với khung rất nhỏ và chưa kiểm soát độc lập theo cảnh. Các điều kiện quan sát là nguyên nhân nghi ngờ, chưa chứng minh quan hệ nhân quả.

**Bất định nhãn còn treo:** 11/41 ảnh vẫn có cờ chưa đóng — 9 ảnh `very_small_or_occluded; second review recommended` và 2 ảnh `crowd_region_present; individual completeness uncertain` (`error_analysis.csv`). Chưa có lượt duyệt chéo thứ hai cho các ảnh này, nên số khung nhỏ/bỏ sót ở chúng là cận trên dưới nhãn hiện tại.

**Thiếu kiểm soát ngược:** chưa chạy (a) các lượt chọn ngẫu nhiên khác trên cùng pool để xác nhận 2/20 không phải giá trị do seed, (b) một công thức điểm thay thế hoặc ngưỡng confidence khác để tách "điểm cao do nhiều tín hiệu nhiễu" khỏi "ảnh thật sự có lỗi". Ba ảnh đề xuất không có lỗi mục tiêu là bằng chứng cho thiên lệch thứ nhất.

**Độ phủ minh họa:** mới có 1/3 ca chọn sai được vẽ hình, là `coco-000000151480` (hạng 3). Hai ca còn lại — `coco-000000309655` (hạng 16) và `coco-000000249219` (hạng 18) — chưa công bố vì `share_allowed=review`. `coco-000000309655` mang CC BY 2.0 nên có thể bổ sung ngay sau khi xác nhận lại oEmbed Flickr; `coco-000000249219` là by-nc nên cần quyết định quyền riêng.


**Bước tiếp theo:** kiểm chéo các ảnh còn cờ bất định; đánh giá thêm các lượt chọn ngẫu nhiên trên cùng pool để đo độ ổn định. Nếu thử thay đổi ngưỡng hoặc công thức điểm, phát triển trên dev và dùng một pool mới chưa xem nhãn để xác minh.

## 6. Demo và đóng góp

### 6.1. Đóng góp thành viên

| STT | Họ và tên | Mã học viên | Ảnh bổ sung phụ trách | Công việc | Trạng thái |
|---:|---|---|---:|---|---|
| 1 | Phạm Trọng Hiện | 2A202603218 | 7 | Kiểm tra và hiệu chỉnh GT | Hoàn tất |
| 2 | Hà Thanh Tùng | 2A202603036 | 7 | Kiểm tra và hiệu chỉnh GT | Hoàn tất |
| 3 | Đặng Minh Huy | 2A202603162 | 7 | Kiểm tra và hiệu chỉnh GT | Hoàn tất |
| 4 | Trương Tuấn Vũ | 2A202603078 | 7 | Kiểm tra và hiệu chỉnh GT | Hoàn tất |
| 5 | Võ Nguyễn Thành Phát | 2A202603195 | 7 | Kiểm tra và hiệu chỉnh GT | Hoàn tất |
| | **Tổng** | **5 thành viên** | **35** | | |

Phân công 35 ảnh bổ sung dùng seed 16, chi tiết tại [assignments.csv](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A/blob/fd9d37263965732fca15f3922d05e3de52a24c48/evidence/gt_review/assignments.csv). Sáu ảnh kiểm trước đó được ghi riêng trong GT. Người nộp xác nhận nhóm đã hoàn tất kiểm tra toàn bộ 41 ảnh ngày **30/11/2026**.

Bảng trên chỉ là **phân công rà soát GT**, không phải phân công theo hạng mục công việc (pipeline, tải dữ liệu, viết báo cáo, chuẩn bị demo). Lịch sử Git của nhánh `main` có các tác giả `Truong Tuan Vu`, `tungh`, `Phạm Trọng Hiện`, `tungsw-IT`, `phoebin`, `unknown` với message `update`/`ahihi`; ánh xạ tác giả Git ↔ mã học viên **không tách được từng hạng mục**. Muốn được ghi nhận đóng góp ở tiêu chí 5, cần **điền bảng dưới đây trước khi nộp** (đánh dấu TODO): ai làm phần nào, kèm minh chứng, và xác nhận chéo giữa thành viên:

| Thành viên | Hạng mục thật đã làm | Minh chứng đính kèm |
|---|---|---|
| *(TODO – điền)* | pipeline / chọn ảnh / rà soát GT / báo cáo / demo | commit, ảnh chụp màn hình công cụ GT, chữ ký chéo |

### 6.2. Demo và giải thích ca sai

[evidence/demo_log.txt](evidence/demo_log.txt) ghi việc thực thi tự động các bước xác minh, tạo hình và kiểm tra bài nộp. Khi rút gọn bài nộp, dòng phân trần "không phải xác nhận học viên đã trình bày" từng bị xoá khỏi bản liên kết ở commit `fd9d372`; bản trong thư mục này đã khôi phục dòng đó ở đầu log và giữ nguyên phần cũ. Log **chứng minh lệnh chạy được**, không chứng minh thành viên nào demo trực tiếp; repo hiện **không có bằng chứng buổi demo trực tiếp**.

Hai lượt chạy lại ngày 30/11/2026 được ghi cuối log: `python -B scripts/test_hashes.py` (3 kiểm thử đạt) và `python -B scripts/check_submission.py` (`status: passed`). Lượt chạy lại báo `local_image_checksums_checked: 0` vì thư mục nộp gọn không kèm `data/`; lượt gốc trên máy có ảnh nguồn kiểm được 500 checksum.

Để đủ bằng chứng demo, cần bổ sung: tên người trình bày cho từng phần, ảnh chụp màn hình công cụ `gt_pipeline.py serve` khi đang rà soát nhãn, và đầu ra thật của `python scripts/check_submission.py` chạy trên máy người chấm.

Ca sai dùng để giải thích là `coco-000000151480` ở mục 4.1: ảnh có điểm đề xuất cao nhưng không có người nhỏ dưới 32 px theo GT đang xét. Dù có 30 người không ghép được với dự đoán, các đối tượng này không thuộc nhóm người nhỏ, nên ảnh không có lỗi mục tiêu. Tổng điểm từ tín hiệu dự đoán có thể ưu tiên nhầm ảnh; vì vậy điểm cao vẫn cần đối chiếu GT.

Trạng thái trong [submission.json](submission.json) hiện là `completed`. Trạng thái này không thay thế bằng chứng demo trực tiếp hoặc kết quả kiểm tra lại trên bản nộp hiện tại.
