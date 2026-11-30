# Quy tắc gán và kiểm tra GT người trong ảnh 2D

## Đối tượng và tọa độ

Gán lớp người cho cá thể người thật xác định được trong cảnh. Không gán động vật, mô hình đồ chơi, ghế hoặc hình phản chiếu không xác định thành người. Mỗi người một khung; khung các người khác nhau có thể chồng nhau.

GT lưu dạng `[x1, y1, x2, y2]` theo pixel ảnh gốc:

- Gốc tọa độ ở góc trên trái; x tăng sang phải, y tăng xuống dưới.
- `0 ≤ x1 < x2 ≤ width`, `0 ≤ y1 < y2 ≤ height`.
- Bao phần người nhìn thấy, gồm đầu và tay/chân nhìn thấy; không mở rộng chỉ để chứa đồ vật đi kèm.
- Người dang tay/chân có thể tạo khung nhiều nền trống; không thu khung làm mất chi thể.
- Người che khuất hoặc bị cắt mép: không suy đoán phần cơ thể không nhìn thấy. Ghi chú cách xử lý nếu nhãn kế thừa khác quy ước.

Ví dụ chuyển COCO `[x, y, w, h]` sang GT: `[x, y, x+w, y+h]`. Quy tắc chiều cao người nhỏ trong đánh giá là `y2-y1 < 32`, luôn tính ở kích thước gốc.

## Người nhỏ, vùng crowd và nhãn thiếu

Phóng to ảnh và kiểm cả tiền cảnh, hậu cảnh, mép ảnh, sau kính. Chỉ thêm khung khi đủ căn cứ xác định cá thể. Nếu vùng quá nhỏ hoặc mơ hồ, ghi `review_flags` thay vì khẳng định chắc chắn. Không dùng dự đoán mô hình làm bằng chứng duy nhất để gán người.

Nhãn COCO có thể thiếu cá thể. Giữ nguồn nhãn ở `origin`, ghi phần thêm/xóa/sửa ở `review_note`. Vùng crowd gốc được lưu riêng ở `ignore_regions`; không tính một vùng crowd là một người nhỏ. Các khung cá thể tách được được đánh giá riêng. Bộ hiện tại không triển khai toàn bộ giao thức COCO mAP.

## Điều kiện quan sát và trạng thái

`difficulty` mô tả độ khó tương đối, không đồng nghĩa ảnh phải có lỗi. Người lớn, rõ nét thường dễ; nhỏ/xa, đông người hoặc che khuất thường khó. Người lớn với tư thế lạ vẫn có thể khó. Ghi cụ thể điều kiện nhìn thấy, không suy ra ảnh ban đêm chỉ vì vùng tối.

| Trường/trạng thái | Ý nghĩa |
|---|---|
| `origin` | Nguồn khởi tạo nhãn |
| `review_note` | Thao tác kiểm và sửa thực tế |
| `review_flags` | Vùng chưa chắc chắn, cần xem thêm |
| `assigned_reviewer` | Người được phân công, không phải xác nhận đã làm |
| `reviewer` | Thông tin người/cách đã kiểm ghi trong tệp |
| `draft` | Nháp hoặc cần kiểm lại |
| `reviewed` | Rà soát trực quan, chưa có xác nhận thành viên |
| `approved` | Có tên người kiểm và xác nhận đã duyệt |

Chỉ duyệt sau khi đã kiểm; sửa khung trên giao diện sẽ đưa ảnh về nháp. Nguồn GT không được gọi là tự vẽ từ đầu nếu kế thừa COCO.

## Thực hiện

Xem [bước 5 trong GUIDE](../GUIDE.md#5-gán-và-rà-soát-ground-truth). GT nằm tại [annotations.json](../evidence/gt_review/annotations.json). Sau khi thay GT, chạy prelabel lại để chốt hash mới trước khi đánh giá.
