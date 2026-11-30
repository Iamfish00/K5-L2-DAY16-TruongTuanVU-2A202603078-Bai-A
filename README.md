# 2A202603078 – Trương Tuấn Vũ – Day 16, Đề A

Tìm ảnh có người nhỏ bị YOLOv8n bỏ sót, so sánh với chọn ngẫu nhiên trên cùng kho ứng viên.

**Báo cáo duy nhất (6 mục): [submission/REPORT.md](submission/REPORT.md).**

## Thành viên

| Họ và tên | Mã học viên |
|---|---|
| Phạm Trọng Hiện | 2A202603218 |
| Hà Thanh Tùng | 2A202603036 |
| Đặng Minh Huy | 2A202603162 |
| Trương Tuấn Vũ | 2A202603078 |
| Võ Nguyễn Thành Phát | 2A202603195 |

## Cấu trúc chính trong Explorer

```text
configs/
└── lab.json                Cấu hình thử nghiệm
scripts/                    Pipeline, công cụ tải và kiểm tra GT
docs/                       Tài liệu tham khảo và quy ước kỹ thuật
submission/
├── REPORT.md               Báo cáo duy nhất
└── images/                 3 ảnh minh họa
evidence/                   GT và các bảng kết quả
README.md                   Giới thiệu project
GUIDE.md                    Hướng dẫn làm từng bước
requirements.txt            Thư viện
submission.json             Thông tin nộp bài
data_manifest.csv           Thông tin nguồn dữ liệu
```

Explorer được cấu hình để ẩn thư viện, cache và các thư mục hỗ trợ (`data/`, `outputs/`, `experiments/`). Các tệp vẫn tồn tại và lệnh chạy, đường dẫn minh chứng vẫn dùng bình thường; thiết lập nằm trong `.vscode/settings.json`.

Giữ tên và cột JSON/CSV theo mẫu đề A. `data/`, `.venv/`, trọng số `.pt` và preview chưa duyệt chia sẻ giữ cục bộ. `experiments/` là bản lưu lịch sử.

## Tài liệu kỹ thuật

Xem [docs/](docs/INDEX.md): [nguồn tham khảo](docs/REFERENCES.md), [quy tắc gán GT](docs/ANNOTATION_GUIDELINE.md), [phương pháp](docs/METHOD.md), [lỗi thường gặp](docs/COMMON_ERRORS.md). Hướng dẫn từng bước ở [GUIDE.md](GUIDE.md); báo cáo kết quả ở [submission/REPORT.md](submission/REPORT.md).

## Cài đặt và chạy

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Lần chạy mới: `scripts/download_data.py` → `scripts/lab.py prepare` → `scripts/lab.py predict` → `scripts/lab.py select` → `scripts/lab.py verify`. Chạy bằng Python trong `.venv`; không ghi đè lần đã chốt.

Chạy lại đánh giá GT hiện tại:

```powershell
.\.venv\Scripts\python.exe scripts/gt_pipeline.py prelabel
.\.venv\Scripts\python.exe scripts/gt_pipeline.py evaluate
.\.venv\Scripts\python.exe scripts/check_submission.py
```

Công cụ kiểm nhãn: `scripts/gt_pipeline.py serve`, mở http://127.0.0.1:8876. Chi tiết: [hướng dẫn GT](GUIDE.md).

## Kết quả

500 ảnh: 100 dev, 240 pool, 160 excluded. Mỗi phương pháp chọn 20 ảnh; tổng 38 ảnh khác nhau. GT bổ sung gồm 38 ảnh đó và 3 ảnh đối chiếu.

| Phương pháp | Ảnh có lỗi / ảnh chọn | Tỷ lệ |
|---|---:|---:|
| Ngẫu nhiên | 2/20 | 10% |
| Đề xuất | 17/20 | 85% |

Chênh **+75 điểm phần trăm**. Kết quả COCO và GT rà soát lưu riêng; đây là tỷ lệ tìm ảnh có lỗi, không phải cải thiện recall của mô hình.

Bằng chứng: [COCO](evidence/results.csv), [GT rà soát](evidence/gt_review/reviewed_results.csv), [phân tích lỗi](evidence/gt_review/error_analysis.csv), [ghi công ảnh](evidence/ATTRIBUTION.md).

Người nộp đã xác nhận đủ 5 thành viên và hoàn tất kiểm nhãn toàn bộ 41 ảnh ngày 30/11/2026. GT và phân công đã cập nhật hoàn tất; `submission.json` là `completed` cho phần kỹ thuật và báo cáo. Demo trực tiếp được bỏ qua theo phạm vi yêu cầu; repo bài nộp: [GitHub](https://github.com/Iamfish00/K5-L2-DAY16-TruongTuanVU-2A202603078-Bai-A).
