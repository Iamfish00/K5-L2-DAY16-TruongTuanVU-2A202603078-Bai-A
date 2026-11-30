# Lỗi thường gặp

Thực hiện lệnh từ thư mục gốc project. Lệnh chạy đầy đủ nằm trong [GUIDE.md](../GUIDE.md).

| Hiện tượng | Cách kiểm tra/xử lý |
|---|---|
| `ModuleNotFoundError` | Dùng `.\.venv\Scripts\python.exe` và cài `-m pip install -r requirements.txt` trong đúng môi trường |
| `py` trỏ tới Python cũ | Dùng `python` để tạo venv, sau đó dùng đường dẫn Python của venv như GUIDE |
| Localhost không tải | Chạy `scripts/gt_pipeline.py serve`, giữ Terminal; mở `http://127.0.0.1:8876` trên Chrome/Edge và tải lại |
| Cổng 8876 đang dùng | Kiểm tra Terminal đã có server chưa; dùng server hiện có hoặc dừng đúng server bằng Ctrl+C trước khi chạy lại |
| Đã lưu nhưng chưa được duyệt | “Lưu” lưu dữ liệu; cần kiểm nhãn, điền tên, tích xác nhận và lưu lại để có approved |
| Không chạy được prelabel vì GT chưa duyệt | Duyệt nhãn thực tế; hoặc dùng `--allow-reviewed` cho trạng thái reviewed như GUIDE. Cờ này không chấp nhận draft |
| GT thay đổi sau prelabel | Chạy lại prelabel rồi evaluate; không sửa hash bằng tay để vượt kiểm tra |
| `Selection already locked` | Giữ nguyên lần thử; dùng thư mục thử nghiệm mới nếu cần prepare/predict lại |
| Không tìm thấy ảnh/nhãn trên máy khác | Dữ liệu gốc không đi kèm Git; tải lại và đối chiếu ID/checksum trong manifest |
| Lỗi tải mạng hoặc tải trọng số | Kiểm tra kết nối và thông báo lỗi; không ghi dữ liệu chưa tải là đã hoàn thành |
| Lỗi hiển thị tiếng Việt trong Terminal | Chạy Python với `-X utf8`, ví dụ `.\.venv\Scripts\python.exe -X utf8 scripts/check_submission.py` |

## Trước khi kết luận kết quả sai

Kiểm tra nguồn nhãn đang xét là COCO hay GT rà soát; tọa độ phải theo ảnh gốc. Phân biệt người bị bỏ sót nói chung với người nhỏ dưới 32 px. Đối chiếu ngưỡng confidence, IoU và các vùng chưa chắc chắn trước khi sửa nhãn hoặc quy tắc.

Màu của ảnh minh họa: xanh dương là GT; xanh lá là dự đoán; đỏ là người nhỏ bỏ sót; cam là người không nhỏ bỏ sót. Màu đỏ trong màn hình gán GT chỉ là màu khung đang chỉnh, không phải kết luận mô hình bỏ sót.
