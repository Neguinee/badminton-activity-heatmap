"""Huấn luyện YOLOv8 (bounding box) phát hiện vận động viên cầu lông.

Lưu ý: Chỉ dùng object detection thuần túy (yolov8n.pt), KHÔNG dùng pose/MediaPipe.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 bounding-box detector cho vận động viên cầu lông."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/data.yaml",
        help="Đường dẫn tới file data.yaml (mặc định: data/data.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Trọng số gốc (chỉ dùng bản detection thường, không dùng -pose).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Số epoch train.")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Thiết bị train: '0' (GPU NVIDIA) hoặc 'cpu'.",
    )
    parser.add_argument("--project", type=str, default="runs", help="Thư mục lưu kết quả.")
    parser.add_argument("--name", type=str, default="badminton_player", help="Tên thư mục con.")
    parser.add_argument(
        "--output-weights",
        type=str,
        default="weights/best.pt",
        help="Nơi chép file best.pt sau khi train xong.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if "pose" in args.model.lower():
        raise ValueError(
            "Đồ án không dùng pose estimation. Hãy dùng bản detection thường (vd: yolov8n.pt)."
        )

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy '{data_path}'.")

    model = YOLO(args.model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    save_dir = (
        Path(results.save_dir)
        if results is not None and hasattr(results, "save_dir")
        else Path(args.project) / args.name
    )
    best_pt = save_dir / "weights" / "best.pt"
    if best_pt.exists():
        dst = Path(args.output_weights)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dst)
        print(f"\nĐã chép trọng số tốt nhất sang: {dst}")
    else:
        print(f"\nKhông tìm thấy {best_pt}, hãy kiểm tra trong {save_dir}.")


if __name__ == "__main__":
    main()