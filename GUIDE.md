# Hướng dẫn từng bước – Day 16, Đề A

Tài liệu nền và quy ước: [docs/INDEX.md](docs/INDEX.md).

Chạy các lệnh PowerShell tại thư mục gốc project. Nếu chỉ xem kết quả đã làm, thực hiện **bước 8**; nếu kiểm/sửa GT, bắt đầu **bước 5**. Bước 1–4 dành cho lần thử nghiệm mới ở thư mục riêng, không ghi đè lần đã chốt trong project này.

## 1. Chuẩn bị môi trường

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Tải dữ liệu

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py
```

Tải 500 ảnh COCO validation, seed 16. Ảnh và nhãn lưu trong `data/fiftyone/coco-2017/validation/`. Lần tải đầu có thể tải bộ nhãn lớn dù chỉ lấy 500 ảnh.

## 3. Chuẩn bị và chia tập

```powershell
.\.venv\Scripts\python.exe scripts/lab.py prepare
```

Sàng lọc metadata giấy phép, tạo manifest và chia 100 dev, 240 pool, 160 excluded cho dữ liệu hiện tại. `configs/lab.json` chứa cấu hình. Giữ `evidence/prior_split_100.json` để chặn ảnh đã dùng ở lần cũ khỏi pool mới. Chưa dùng nhãn để chọn ảnh.

## 4. Chạy detector và chốt hai danh sách

```powershell
.\.venv\Scripts\python.exe scripts/lab.py predict
.\.venv\Scripts\python.exe scripts/lab.py select
.\.venv\Scripts\python.exe scripts/lab.py verify
```

Chạy YOLOv8n, chọn 20 ảnh ngẫu nhiên và 20 ảnh điểm cao; lưu danh sách trước khi đối chiếu nhãn COCO. Hai danh sách có 38 ảnh khác nhau. Kết quả gốc nằm trong `evidence/results.csv` và `evidence/selected.csv`. Không chỉnh quy tắc theo pool đã xem nhãn rồi báo là cùng thử nghiệm.

## 5. Gán và rà soát Ground Truth

```powershell
.\.venv\Scripts\python.exe scripts/gt_pipeline.py serve
```

Mở [công cụ kiểm GT](http://127.0.0.1:8876). Giữ Terminal chạy; Ctrl+C để dừng.

1. Chọn ảnh; kiểm tra mọi người nhìn thấy, thêm box thiếu hoặc xóa/vẽ lại box sai.
2. Box bao phần người nhìn thấy; không gán đồ chơi, ghế hay phản chiếu thành người.
3. Điền độ khó và điều kiện quan sát, ghi rõ đã sửa gì. Vùng chưa đủ rõ được ghi chú thay vì đoán.
4. Điền tên người thực sự kiểm, tích duyệt sau khi kiểm xong, rồi bấm **Lưu tất cả**.

GT tại [annotations.json](evidence/gt_review/annotations.json) gồm 38 ảnh được chọn và 3 ảnh dev đối chiếu. Nguồn khung được giữ để phân biệt nhãn kế thừa và phần hiệu chỉnh:

| Trạng thái | Ý nghĩa |
|---|---|
| `approved` | Có người kiểm xác nhận đã duyệt |
| `reviewed` | Đã rà soát trực quan, chưa có xác nhận thành viên |
| `draft` | Nháp hoặc vừa sửa, cần kiểm lại |

Phân công 35 ảnh: [assignments.csv](evidence/gt_review/assignments.csv), mỗi thành viên 7 ảnh. Người nộp đã xác nhận nhóm hoàn tất kiểm tra ngày 30/11/2026; thông tin xác nhận được ghi trong GT và bảng phân công. Các trường `review_flags` và `ignore_regions` lưu vùng bất định/crowd. Bộ ảnh được rà soát sau kết quả cũ, không phải test độc lập.

## 6. Chốt GT và chạy pre-label mới

Trạng thái hiện tại: cả 41 ảnh approved theo xác nhận hoàn tất của người nộp:

```powershell
.\.venv\Scripts\python.exe scripts/gt_pipeline.py prelabel
```

Không cần cờ nới điều kiện vì toàn bộ GT đã duyệt. Chương trình chốt hash GT trước suy luận và lưu pre-label vào `outputs/gt_review/prelabels.json`. Nếu sửa khung sau này, cần duyệt lại rồi chạy prelabel trước evaluate.

## 7. Đối chiếu và phân tích lỗi

```powershell
.\.venv\Scripts\python.exe scripts/gt_pipeline.py evaluate
.\.venv\Scripts\python.exe scripts/finalize_evidence.py
```

Nếu GT thay đổi, chạy lại bước 6 trước bước này. Quy tắc: người nhỏ cao dưới 32 px trên ảnh gốc; confidence ≥0,30; ghép một-một với IoU ≥0,50.

- [error_analysis.csv](evidence/gt_review/error_analysis.csv): kết quả và điều kiện từng ảnh.
- [reviewed_results.csv](evidence/gt_review/reviewed_results.csv): tỷ lệ ảnh có lỗi của hai cách.
- [reviewed_selected.csv](evidence/gt_review/reviewed_selected.csv): danh sách và kết quả từng ảnh.
- `data/gt_review_previews/`: ảnh đối chiếu cục bộ.
- [submission/images](submission/images): ba hình đã kiểm quyền, mỗi hình gồm ảnh gốc, GT, pre-label và đối chiếu.

Nhỏ/xa, che khuất, tối hoặc mờ chỉ ghi khi có cơ sở quan sát; chưa khẳng định nguyên nhân nhân quả. Trong hình đối chiếu: xanh dương = GT, xanh lá = dự đoán, đỏ = người nhỏ bỏ sót, cam = người không nhỏ bỏ sót.

## 8. Kiểm tra và đọc báo cáo

```powershell
.\.venv\Scripts\python.exe scripts/check_submission.py
```

Chỉ kiểm tra minh chứng đã lưu cũng có thể dùng `python scripts/check_submission.py`, không cần tải mô hình. Kết quả kiểm tra tại `evidence/technical_check.json`.

Báo cáo duy nhất: [submission/REPORT.md](submission/REPORT.md). Ghi công ảnh: [evidence/ATTRIBUTION.md](evidence/ATTRIBUTION.md).

Kết quả hiện tại: ngẫu nhiên **2/20 (10%)**, đề xuất **17/20 (85%)**, chênh **+75 điểm phần trăm**. Đây là hiệu quả chọn ảnh có lỗi, không phải cải thiện recall của detector. Phần demo trực tiếp nằm ngoài phạm vi đã yêu cầu; repo bài nộp: [GitHub](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A).
