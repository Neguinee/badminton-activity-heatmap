# Model Weights (`best.pt`)

## Thông tin huấn luyện
- **File trọng số:** `weights/best.pt` (~6.20 MB, tự động chép từ `runs/detect/runs/badminton_player/weights/best.pt`)
- **Model gốc:** `yolov8n.pt` (object detection bounding box, **không** dùng pose/keypoint hay MediaPipe)
- **Kiến trúc (fused):** `73 layers`, `3,132,950 parameters`, `8.6 GFLOPs`
- **Dataset:** `data-badminton` v1 — [Roboflow Universe](https://universe.roboflow.com/nguyns-workspace-3vaub/data-badminton/dataset/1)
- **Số nhãn (`nc`):** `2` (`0: player 1`, `1: player 2`)
- **Phần cứng huấn luyện:** CPU (`Intel Core i7-14650HX`)
- **Cấu hình huấn luyện:** `model=yolov8n.pt`, `epochs=50`, `batch=16`, `imgsz=640`, `device=cpu`

## Kết quả đánh giá (tập `val` — `120` ảnh, `237` instances)

| Class | Images | Instances | Precision (`P`) | Recall (`R`) | `mAP@50` | `mAP@50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **all** | 120 | 237 | **0.934** | **0.849** | **0.967** | **0.759** |
| **player 1** | 119 | 119 | 0.868 | 0.992 | 0.99 | 0.825 |
| **player 2** | 118 | 118 | 1 | 0.706 | 0.943 | 0.693 |

## Cách lấy / tải model
- File trọng số `weights/best.pt` (`6,502,186` bytes, dưới giới hạn 100 MB của GitHub) được lưu trực tiếp trong repository.