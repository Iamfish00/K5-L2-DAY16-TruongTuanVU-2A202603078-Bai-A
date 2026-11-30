# Phương pháp và quy trình đánh giá

## Hai luồng trong project

**Tìm ảnh có lỗi:** tải dữ liệu → sàng lọc quyền/chia tập → suy luận → chọn ngẫu nhiên và xếp hạng → khóa danh sách → mở nhãn đối chiếu.

**Kiểm GT bổ sung:** giữ nguyên danh sách → rà soát/sửa GT → khóa hash GT → suy luận mới → ghép khung → xuất bảng lỗi và hình minh họa.

GT bổ sung được rà soát sau khi đã có kết quả cũ. Một lượt suy luận mới không biến bộ đó thành test độc lập hoặc gán nhãn làm mù. Kết quả COCO gốc và GT rà soát được lưu riêng.

## Confidence và điểm ảnh

Confidence là điểm mô hình gán cho dự đoán; không coi nó là xác suất đã được hiệu chuẩn. Detector thu tín hiệu ở 0,05. Điểm ảnh cộng `(1-confidence)` cho khung người cao dưới 32 px, confidence từ 0,05 đến dưới 0,30. Xếp giảm dần; hòa điểm dùng sample_id tăng dần.

Baseline chọn K ảnh không hoàn lại bằng seed cố định. Proposed cũng chọn K ảnh từ cùng pool. Tập dev giữ riêng; các ảnh lần thử cũ không vào pool mới. Quy tắc và cấu hình thực tế: [configs/lab.json](../configs/lab.json).

## IoU và bỏ sót

```text
IoU = diện tích giao / diện tích hợp của hai khung
```

NMS IoU=0,70 được dùng trong suy luận để lọc các dự đoán chồng nhau. IoU ghép nhãn=0,50 dùng cho đánh giá; đây là hai ngưỡng khác vai trò.

Chỉ lấy dự đoán confidence ≥0,30 để đối chiếu. Ghép một-một, xét cặp có IoU cao trước. Người nhỏ không được ghép là bỏ sót; ảnh có ít nhất một người nhỏ bỏ sót có `verified=true`. Chương trình không đánh giá toàn bộ precision/mAP của detector.

## Chỉ số và đầu ra

```text
Tỷ lệ ảnh có lỗi = số ảnh có lỗi mục tiêu / số ảnh đã chọn
Chênh điểm phần trăm = 100 × (tỷ lệ proposed − tỷ lệ baseline)
```

Không lấy số người bỏ sót chia cho số ảnh rồi gọi đó là tỷ lệ ảnh có lỗi. Không xem kết quả tìm ảnh là cải thiện recall sau huấn luyện, vì bài không huấn luyện lại mô hình.

- [evidence/selected.csv](../evidence/selected.csv): hai danh sách theo nhãn COCO, giữ tên mẫu đề A.
- [reviewed_selected.csv](../evidence/gt_review/reviewed_selected.csv): cùng danh sách, đánh giá theo GT rà soát.
- [error_analysis.csv](../evidence/gt_review/error_analysis.csv): số người, người nhỏ, bỏ sót và điều kiện từng ảnh.
- [submission/images](../submission/images): hình bốn ô ảnh gốc, GT, pre-label và đối chiếu.

Phân tích xa, nhỏ, tối, mờ hoặc che khuất là giả thuyết từ quan sát; cần thử nghiệm kiểm soát để kết luận nhân quả. Các vùng chưa chắc chắn vẫn phải được ghi nhận.
