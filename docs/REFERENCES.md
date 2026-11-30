# Tài liệu tham khảo

Ngày kiểm tra liên kết: **30/11/2026**. Bảng phân biệt tài liệu kỹ thuật với điều khoản sử dụng. Đây là bản tổng hợp ngắn, không phải bản sao toàn văn tài liệu nguồn.

## Tài liệu kỹ thuật

| Mã | Nguồn chính thức | Nội dung dùng trong bài | Áp dụng |
|---|---|---|---|
| R01 | [Ultralytics – Predict](https://docs.ultralytics.com/modes/predict/) | Cấu hình suy luận và đối tượng kết quả chứa khung, confidence | `scripts/lab.py`, `scripts/gt_pipeline.py` lấy khung người để chọn ảnh và đối chiếu |
| R02 | [Ultralytics – YOLOv8](https://docs.ultralytics.com/models/yolov8/) | Thông tin họ mô hình và trọng số pretrained | Chọn `yolov8n.pt` có sẵn; không huấn luyện lại |
| R03 | [FiftyOne – COCO 2017](https://docs.voxel51.com/dataset_zoo/datasets/coco_2017.html) | Tải tập con COCO cùng nhãn và metadata | `scripts/download_data.py` tải 500 ảnh validation với seed 16 |

Tài liệu web có thể thay đổi ví dụ theo mô hình mới. Bài này giữ mô hình, phiên bản và cấu hình đã chạy; xem [requirements.txt](../requirements.txt), [lab.json](../configs/lab.json) và [environment.json](../outputs/environment.json).

## Dữ liệu và giấy phép

| Mã | Nguồn | Cách áp dụng |
|---|---|---|
| R04 | [COCO – Terms of Use, mã nguồn trang chính thức](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm) | Phân biệt nhãn COCO theo CC BY 4.0 với quyền ảnh thuộc chủ sở hữu |
| R05 | [Ultralytics License](https://www.ultralytics.com/license) | Điều kiện sử dụng mã và trọng số, tách khỏi giấy phép ảnh |
| R06 | [Creative Commons – CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | Ghi công tác giả, dẫn nguồn/giấy phép và mô tả thay đổi của ba minh họa |

Nguồn và tác giả từng ảnh: [ATTRIBUTION.md](../evidence/ATTRIBUTION.md). Metadata đối chiếu Flickr: [flickr_attribution.json](../outputs/flickr_attribution.json). Các ảnh chưa đủ cơ sở chia sẻ không được đưa vào `submission/images/`.

## Quy tắc do project lựa chọn

Các nguồn trên hỗ trợ sử dụng công cụ; không chứng minh sẵn hiệu quả của phương pháp đang thử. Project tự chọn:

- Người nhỏ theo **chiều cao khung dưới 32 px trên ảnh gốc**, không phải định nghĩa COCO small theo diện tích.
- Confidence tín hiệu 0,05; confidence chấp nhận 0,30; NMS IoU 0,70; IoU ghép nhãn 0,50.
- Tổng `(1 − confidence)` của các dự đoán người nhỏ dưới ngưỡng chấp nhận để xếp hạng ảnh.
- K=20, seed=16 và cách chia dữ liệu.

Hiệu quả được đo bằng đối chứng cùng kho ảnh trong báo cáo; không gán kết quả thực nghiệm hoặc công thức này cho tác giả tài liệu tham khảo.
