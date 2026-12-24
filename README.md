# NutritionOCR v3
Bản dùng trọng số YOLOv8n của lần huấn luyện NutritionOCR_20261223_223955. Mở thư mục đã giải nén, giữ models/ bên cạnh NutritionOCR_v3.pyz. Dùng môi trường riêng cho v3.

## Windows 10/11
1. Cài Python 3.11 x64 có Python Launcher. Kiểm tra bằng py -3.11 --version.
2. Nhấp đúp start_windows.bat. Lần đầu cần Internet để cài các thư viện CPU trong .venv. Chờ dòng địa chỉ xuất hiện và giữ cửa sổ này mở.
3. Mở http://127.0.0.1:8767 trên trình duyệt. Ctrl+C dừng ứng dụng. Nếu cổng bận, chạy lệnh bên dưới với --port 8768 và mở cổng tương ứng.
4. Để cài thủ công trong PowerShell, mở terminal tại thư mục chứa file .pyz rồi chạy

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe NutritionOCR_v3.pyz --port 8767
```

Linux CPU dùng python3.11 -m venv .venv, sau đó thay đường dẫn .venv của Windows trong các lệnh bằng .venv/bin/python. Môi trường kiểm thử là Linux CPU Python 3.11. Giới hạn tải web dưới 16 MB và tối đa 25 megapixel mỗi ảnh.

## Kịch bản demo
- Chọn data/bao_bi_yen_mach.png, tiếng Anh, ngưỡng 0,61, bỏ chọn Ảnh đã cắt. Đây là thiết kế bao bì công bố. Đối chiếu khung xanh và điểm tin cậy. Bấm từng bước Cắt bảng, Nắn ảnh, Giảm chói, CLAHE. Chỉ nắn khi có đường biên tứ giác phù hợp.
- Đọc hai cột OCR gốc và sau DIP, kiểm tra dấu thập phân, đơn vị và khẩu phần trước khi dùng. Một số hàng có thể bị bỏ qua. Giảm chói chỉ điều chỉnh cường độ sáng tại các điểm nổi bật.
- Thử data/viet.png ở chế độ tiếng Việt. Việt + Anh dùng mô hình Latin. Với ảnh đã cắt sát bảng, bật Ảnh đã cắt để bỏ qua YOLO. Khi YOLO bỏ sót, có thể giảm ngưỡng và thử lại hoặc cắt ảnh bên ngoài. Chỉ chọn một cột hàm lượng và giữ cả tiêu đề khẩu phần.
- Chọn nhiều ảnh cùng ngôn ngữ để chạy tuần tự. Chuyển kết quả theo tên tệp. Tải CSV gồm hai chế độ raw và dip, hoặc JSON gồm tọa độ, OCR gốc, thời gian, cảnh báo. Kết quả chính là sau DIP, trường before là trước DIP. Ảnh lỗi có trường error. Tọa độ table.xyxy theo ảnh đã sửa hướng EXIF. Hộp OCR theo ảnh của từng nhánh sau thu nhỏ cạnh dài tối đa 1280 px và nắn phối cảnh nếu áp dụng. Thời gian lần đầu bao gồm nạp mô hình.
- Nếu máy từng đặt NUTRITION_WEIGHTS, hãy bỏ biến này để dùng models/best.pt. Với nhiều vùng phát hiện, chương trình lấy vùng có confidence lớn nhất.

## Chạy dòng lệnh
Trong môi trường ảo đang kích hoạt
```
python NutritionOCR_v3.pyz data/bao_bi_yen_mach.png --lang eng --conf 0.61
python NutritionOCR_v3.pyz data/viet.png --lang vie --cropped
python evaluate.py data/demo.json results-new --conf 0.61
python -m zipapp src -o NutritionOCR_v3.pyz
```
Lệnh cuối dùng sau khi sửa mã nguồn. Dùng dữ liệu gán nhãn theo DATA.md và tên tệp đầu ra mới khi đo bộ ảnh tự chụp. Mỗi lần đánh giá chạy hai cấu hình độc lập, gồm cả phát hiện. Thời gian benchmark gồm nạp mô hình lần đầu. File CSV lưu TP, FP, FN của bộ ba và các ô ma trận nhầm lẫn của tên trường. Một bộ ba phải khớp đồng thời tên, số và đơn vị. Khi không phát hiện bảng, mọi bộ ba gốc đều bị tính là bỏ sót. Xem thêm training/ cho kết quả định vị trên Open Food Facts, results/ cho kết quả trích xuất trên ảnh mẫu. Hai phép đo dùng đối tượng đánh giá khác nhau.

## Kết quả thực đo và giới hạn
- results/web_demo.json và web_demo.csv là bản xuất trình duyệt. Trên toàn trang bao bì yến mạch, YOLO đạt confidence 0,8857 và OCR sau DIP khớp 9/10 bộ ba. Dòng carbohydrate chứa ký tự %6 bất thường nên được cảnh báo. Ảnh demo_viet.png trong cùng lượt bị loại ở bước định vị. Khi thử tiếng Việt, dùng viet.png hoặc giảm ngưỡng xuống 0,30 cho demo_viet.png.
- Trong bốn bố cục mô phỏng của data/demo.json, ngưỡng 0,61 chỉ tìm thấy bảng trên demo_oats.png. Nhánh raw đúng 10/25, nhánh dip đúng 9/25. Kết quả cho thấy ngưỡng theo F1 trên Open Food Facts cần kiểm tra lại ở miền ảnh khác.
- Lượt demo web đầu tiên trên CPU Linux mất khoảng 223 giây khi chạy đồng thời với benchmark. Hãy chạy thử trước khi trình diễn. Đừng dùng thời gian này làm tốc độ dự kiến cho máy cá nhân.
