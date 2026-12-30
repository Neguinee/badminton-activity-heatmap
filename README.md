# Badminton Activity Heatmap

Hệ thống tạo bản đồ nhiệt (heatmap) vùng hoạt động và thống kê vị trí di chuyển của 2 vận động viên cầu lông từ video trận đấu dài 10 phút bằng **YOLOv8n** (chỉ sử dụng *object detection bounding box*, **không** dùng pose/keypoint hay MediaPipe), kết hợp phép biến đổi **Homography** chiếu tọa độ mặt sân thực tế.

![Heatmap vùng hoạt động VĐV cầu lông (10 phút)](outputs/heatmap_10min.png)

## 1. Cấu trúc thư mục

```text
badminton-activity-heatmap/
├── demo/                     # Video gốc đầu vào (bị bỏ qua bởi .gitignore)
│   └── vid badminton.mp4     # Trận AXELSEN vs LEE C.W. (10:00)
├── data/                     # Dataset huấn luyện (bị bỏ qua bởi .gitignore)
├── outputs/
│   ├── coordinates_10min.csv # Tọa độ chiếu mặt sân theo từng mẫu
│   ├── court_corners.json    # Tọa độ 4 góc sân dùng cho Homography
│   ├── demo_annotated.mp4    # Video demo có bounding box (bị bỏ qua bởi .gitignore)
│   ├── heatmap_10min.png     # Bản đồ nhiệt tổng hợp 10 phút
│   └── zone_stats.json       # Thống kê tỷ lệ hoạt động theo vùng sân
├── report/                   # Báo cáo cuối kỳ (PDF)
├── runs/                     # Log và biểu đồ huấn luyện (bị bỏ qua bởi .gitignore)
├── src/
│   ├── court_homography.py   # Chọn 4 góc sân và tính ma trận Homography
│   ├── detector.py           # Nhận diện vận động viên bằng YOLOv8
│   ├── heatmap.py            # Vẽ heatmap và thống kê vùng sân
│   ├── main.py               # Pipeline chạy suy luận và xuất kết quả
│   └── train.py              # Script huấn luyện model YOLOv8n
├── weights/
│   ├── best.pt               # Trọng số tốt nhất sau huấn luyện (~6.20 MB)
│   └── README_weights.md     # Thông tin chi tiết trọng số và kết quả đánh giá
├── .gitignore
├── README.md
└── requirements.txt
```

> Các thư mục/file nặng (`.venv/`, `data/`, `runs/`, `yolov8n.pt`, `demo/vid badminton.mp4`, `outputs/demo_annotated.mp4`) đã được loại trừ trong `.gitignore`.

## 2. Cài đặt môi trường (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Nếu không kích hoạt môi trường ảo, có thể gọi trực tiếp bằng `.\.venv\Scripts\python.exe`.)*

## 3. Huấn luyện & Đánh giá model

- **Dataset:** `data-badminton` v1 — [Roboflow Universe](https://universe.roboflow.com/nguyns-workspace-3vaub/data-badminton/dataset/1)
- **Số lớp (`nc`):** `2` (`0: player 1`, `1: player 2`)
- **Model gốc:** `yolov8n.pt` (fused: `73 layers`, `3,132,950 parameters`, `8.6 GFLOPs`)
- **Phần cứng:** CPU (`Intel Core i7-14650HX`)
- **Cấu hình huấn luyện:** `model=yolov8n.pt`, `epochs=50`, `batch=16`, `imgsz=640`, `device=cpu`

Lệnh huấn luyện lại:

```powershell
.\.venv\Scripts\python.exe src/train.py --data data/data.yaml --epochs 50 --batch 16 --device cpu
```

Kết quả đánh giá trên tập `val` (`120` ảnh, `237` instances) — chi tiết xem thêm tại [`weights/README_weights.md`](weights/README_weights.md):

| Class | Images | Instances | Precision (`P`) | Recall (`R`) | `mAP@50` | `mAP@50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **all** | 120 | 237 | **0.934** | **0.849** | **0.967** | **0.759** |
| **player 1** | 119 | 119 | 0.868 | 0.992 | 0.99 | 0.825 |
| **player 2** | 118 | 118 | 1 | 0.706 | 0.943 | 0.693 |

## 4. Chạy tạo Heatmap từ video

Đặt video đầu vào trong thư mục `demo/` (nếu tên file có khoảng trắng, bắt buộc bọc trong dấu ngoặc kép):

```powershell
.\.venv\Scripts\python.exe src/main.py --video "demo/vid badminton.mp4" --weights weights/best.pt --duration 600 --save-video
```

Khi cửa sổ khung hình đầu tiên xuất hiện, click đúng **4 góc biên ngoài của sân** theo thứ tự **Trên-Trái → Trên-Phải → Dưới-Phải → Dưới-Trái**, sau đó nhấn **Enter**.

Kết quả được tự động xuất vào thư mục `outputs/` (`heatmap_10min.png`, `coordinates_10min.csv`, `court_corners.json`, `zone_stats.json`, `demo_annotated.mp4`).

## 5. Kết quả thực nghiệm (Video 10 phút)

- **Video đầu vào:** `demo/vid badminton.mp4` (`10:00` / `600s`)
- **Tổng mẫu hợp lệ trong sân:** `23,006 / 23,892` (`96.29%`)
- **Video demo có bounding box:** `outputs/demo_annotated.mp4` (`90.0s`, `69.90 MB`) — [Xem video demo trên Google Drive](https://drive.google.com/file/d/1201vkVQ6VOctXlGQH2rYf0lXZUL5E29E/view?usp=drive_link)

### Thống kê phân bố vùng hoạt động (`outputs/zone_stats.json`)



| Nửa sân | Số mẫu | `front` (%) | `mid` (%) | `back` (%) | `left` (%) | `right` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`near_half`** | 13,931 | 6.09 | 71.68 | 22.22 | 51.38 | 48.62 |
| **`far_half`** | 9,075 | 11.83 | 78.15 | 10.02 | 48.57 | 51.43 |

## 6. Tài liệu kèm theo

- Thông tin trọng số và đánh giá model: [`weights/README_weights.md`](weights/README_weights.md)
- Báo cáo cuối kỳ: thư mục [`report/`](report/)