## ADAS5 - Detection, Sign Crop, Distance Warning

Dự án ADAS demo dùng YOLO để:
- phát hiện đối tượng giao thông theo model đã train `best (2).pt`,
- crop và hiển thị `traffic sign` trong khung thông báo,
- hiển thị FPS theo thời gian thực,
- ước lượng khoảng cách đến người/phương tiện,
- cảnh báo khi khoảng cách dưới ngưỡng an toàn.

## 1) Tính năng chính

- Nhận diện class:
  - `traffic light`, `traffic sign`, `car`, `person`, `bus`, `truck`, `rider`, `bike`, `motor`, `train`
- Khung thông báo (notification panel):
  - FPS hiện tại
  - Ảnh crop biển báo gần nhất (`traffic sign`)
  - Danh sách cảnh báo "Too close"
- Hiển thị bounding box:
  - xanh lá: bình thường
  - đỏ: đối tượng đang quá gần
- Xuất video kết quả ra file (`--save`).

## 2) Cấu trúc dự án

- `main.py`: file chạy chính (pipeline đọc frame -> detect -> đo khoảng cách -> render).
- `requirements.txt`: dependency Python.
- `best (2).pt`: model YOLO đã train.
- `out.mp4`: video output (nếu chạy với `--save`).

## 3) Cài đặt môi trường

Yêu cầu:
- Python 3.10+ (khuyên dùng 3.11)
- Windows/Linux đều chạy được (OpenCV + Ultralytics)

Cài dependency:

```bash
python -m pip install -r requirements.txt
```

Nội dung `requirements.txt`:
- `ultralytics`
- `opencv-python`
- `numpy`

## 4) Cách chạy

### 4.1 Chạy webcam realtime

```bash
python main.py --source 0 --show
```

Ghi chú:
- `0` là camera mặc định.
- Bấm `q` hoặc `Esc` trong cửa sổ để thoát.

### 4.2 Chạy video và lưu output

```bash
python main.py --source ".\\input.mp4" --save "out.mp4"
```

### 4.3 Chạy với model cụ thể

```bash
python main.py --weights "best (2).pt" --source ".\\input.mp4" --save "out.mp4"
```

## 5) Tham số CLI

- `--weights` (str): đường dẫn model `.pt`  
  Mặc định: `best (2).pt`
- `--source` (str): nguồn vào  
  - webcam: `0`, `1`, ...
  - video: `path/to/video.mp4`
- `--imgsz` (int): kích thước ảnh suy luận YOLO  
  Mặc định: `640`
- `--conf` (float): ngưỡng confidence  
  Mặc định: `0.35`
- `--iou` (float): ngưỡng IoU cho NMS  
  Mặc định: `0.45`
- `--hfov` (float): góc nhìn ngang camera (độ), dùng để ước lượng khoảng cách  
  Mặc định: `90.0`
- `--show` (flag): bật cửa sổ hiển thị trực tiếp
- `--save` (str): đường dẫn video output (`.mp4` hoặc `.avi`)

## 6) Workflow xử lý (pipeline)

Luồng xử lý chính trong `main.py`:

1. Parse tham số dòng lệnh (`argparse`).
2. Load model YOLO từ `--weights`.
3. Mở nguồn video/webcam (`cv2.VideoCapture`).
4. Vòng lặp theo từng frame:
   - Đọc frame.
   - Tính tiêu cự theo pixel từ `hfov`.
   - Chạy YOLO detect.
   - Chuẩn hóa bbox, map `class_id -> class_name`.
   - Ước lượng khoảng cách cho class có hỗ trợ.
   - Chọn 1 biển báo tốt nhất để crop và đưa vào panel.
   - Sinh danh sách cảnh báo "Too close".
   - Vẽ bbox + label + khoảng cách.
   - Tính FPS (EMA smoothing).
   - Vẽ notification panel (FPS, sign crop, warnings).
   - Ghi frame ra file nếu có `--save`.
   - Hiển thị cửa sổ nếu `--show` hoặc không dùng `--save`.
5. Giải phóng tài nguyên (`cap.release`, `writer.release`, `cv2.destroyAllWindows`).

## 7) Giải thích chi tiết các hàm chính

### `parse_source(src: str) -> Union[int, str]`
- Mục đích: phân biệt input webcam và file video.
- Cách làm:
  - Nếu chuỗi convert được sang số -> trả về `int` (ví dụ `"0"` -> `0`).
  - Nếu không -> giữ nguyên chuỗi đường dẫn file.

### `focal_px_from_hfov(frame_w: int, hfov_deg: float) -> float`
- Mục đích: tính tiêu cự theo đơn vị pixel từ chiều rộng ảnh và FOV ngang.
- Công thức:
  - `focal = (frame_w / 2) / tan(hfov / 2)`
- Dùng tiêu cự này trong công thức ước lượng khoảng cách.

### `estimate_distance_m(label: str, bbox_w_px: int, focal_px: float) -> Optional[float]`
- Mục đích: ước lượng khoảng cách (m) theo chiều rộng bbox.
- Công thức monocular:
  - `distance = (real_width * focal_px) / bbox_width_px`
- `real_width` lấy từ bảng `REAL_WIDTH_M`.
- Trả `None` nếu class không có width chuẩn hoặc bbox lỗi.

### `clamp_box(x1, y1, x2, y2, w, h)`
- Mục đích: ép tọa độ bbox nằm trong frame để tránh lỗi crop/vẽ ngoài ảnh.
- Đồng thời đảm bảo `x2 > x1`, `y2 > y1`.

### `draw_label(img, text, org, fg, bg, scale, thickness)`
- Mục đích: vẽ text có nền màu để dễ đọc.
- Dùng ở cả bbox label và panel thông báo.

### `overlay_notification_panel(frame, fps, sign_crop, warnings)`
- Mục đích: render panel góc trái gồm FPS, thumbnail biển báo, danh sách cảnh báo.
- Điểm quan trọng:
  - Bản hiện tại tối ưu RAM bằng cách blend theo ROI panel (không copy toàn frame), giúp giảm lỗi thiếu bộ nhớ khi video lớn/4K.
  - Nếu không có biển báo -> hiển thị `TRAFFIC SIGN: (none)`.
  - Nếu không có cảnh báo -> hiển thị `No close objects`.

### `main()`
- Điều phối toàn bộ ứng dụng:
  - Parse args
  - Load model + video source
  - Chạy detect và hậu xử lý từng frame
  - Ghi output, hiển thị khung hình
  - Dọn dẹp tài nguyên và kết thúc chương trình

## 8) Logic cảnh báo khoảng cách

- Bảng ngưỡng cảnh báo: `WARN_DISTANCE_M`
  - `person`: 10m
  - `rider/bike`: 12m
  - `motor`: 15m
  - `car`: 18m
  - `bus/truck`: 22m
  - `train`: 30m
- Nếu `distance_m < threshold`:
  - thêm dòng cảnh báo vào panel,
  - đổi bbox sang màu đỏ.

## 9) Các biến cấu hình quan trọng trong code

- `NAMES`: map id class -> tên class.
- `REAL_WIDTH_M`: bề rộng thực (xấp xỉ) của từng loại đối tượng.
- `WARN_DISTANCE_M`: ngưỡng khoảng cách cảnh báo từng class.
- `alpha` trong `main()`: hệ số làm mượt FPS bằng EMA.

## 10) Hạn chế và lưu ý kỹ thuật

- Khoảng cách hiện tại là **ước lượng thô** từ camera đơn (monocular), phụ thuộc:
  - FOV camera (`--hfov`),
  - độ chính xác bbox,
  - kích thước thực giả định (`REAL_WIDTH_M`).
- Không thay thế được cảm biến đo khoảng cách chuyên dụng (stereo, LiDAR, radar).
- Với video 4K/60fps:
  - xử lý nặng, thời gian lâu, tốn RAM/VRAM,
  - có thể giảm tải bằng `--imgsz` thấp hơn (ví dụ 512 hoặc 416).

## 11) Gợi ý tuning thực tế

- Nếu detect chậm:
  - giảm `--imgsz` xuống 512/416,
  - dùng video đầu vào độ phân giải thấp hơn,
  - chạy GPU nếu có CUDA phù hợp.
- Nếu báo sai nhiều:
  - tăng `--conf` (ví dụ 0.45),
  - tinh chỉnh lại `REAL_WIDTH_M` theo ngữ cảnh dữ liệu của bạn.
- Nếu khoảng cách không đúng:
  - đo FOV thật của camera và set `--hfov` chính xác hơn,
  - hiệu chỉnh theo vài mốc khoảng cách thực tế.

## 12) Troubleshooting nhanh

- Không tắt được webcam:
  - click vào cửa sổ `ADAS5`, bấm `q` hoặc `Esc`,
  - hoặc dừng tiến trình bằng `Ctrl + C` ở terminal.
- Lỗi thiếu bộ nhớ OpenCV:
  - đã tối ưu phần panel theo ROI trong bản hiện tại,
  - nếu vẫn nặng: giảm độ phân giải nguồn hoặc `--imgsz`.
- Không mở được source:
  - kiểm tra lại đường dẫn `--source`,
  - thử đường dẫn tuyệt đối,
  - đảm bảo file video không bị khóa.

## 13) Kế hoạch mở rộng (đề xuất)

- Thêm cảnh báo theo TTC (Time-To-Collision).
- Thêm lane departure warning từ segmentation/lane model.
- Ghi log JSON mỗi frame (class, conf, distance, warning).
- Thêm tùy chọn xuất ảnh crop biển báo thành thư mục dataset.

