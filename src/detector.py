from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


class PlayerDetector:
    """Phát hiện VĐV bằng model object detection tự train (không dùng pose/MediaPipe)."""

    def __init__(
        self,
        weights_path: str | Path = "weights/best.pt",
        conf: float = 0.35,
class_ids: tuple[int, ...] = (0, 1),
        foot_y_offset: float = 0.0,
        device: str | None = None,
    ):
        weights = Path(weights_path)
        if not weights.exists():
            raise FileNotFoundError(
                f"Không tìm thấy model tại '{weights}'. "
                "Hãy chạy src/train.py để train hoặc chép file best.pt vào thư mục weights/."
            )
        self.model = YOLO(str(weights))
        self.conf = conf
        self.class_ids = list(class_ids)
        self.foot_y_offset = foot_y_offset
        self.device = device

    def detect(self, frame: np.ndarray) -> list[dict]:
        """Trả về danh sách bbox, độ tin cậy và tọa độ bàn chân (cx, foot_y)."""
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            classes=self.class_ids,
            device=self.device,
            verbose=False,
        )

        detections: list[dict] = []
        boxes = results[0].boxes
        if boxes is None:
            return detections

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            conf = float(box.conf[0].item())
            box_h = y2 - y1

            # Điểm bàn chân: tâm cạnh dưới bounding box
            foot_x = (x1 + x2) / 2.0
            foot_y = y2 - self.foot_y_offset * box_h

            detections.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "conf": conf,
                    "foot": (foot_x, foot_y),
                }
            )
        return detections


def draw_detections(frame: np.ndarray, items: list[dict]) -> None:
    """Vẽ bounding box, điểm bàn chân và tọa độ thực (nếu đã chiếu qua Homography)."""
    for item in items:
        x1, y1, x2, y2 = map(int, item["bbox"])
        fx, fy = map(int, item["foot"])
        conf = item["conf"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
        cv2.circle(frame, (fx, fy), 5, (0, 0, 255), -1)

        label = f"Player {conf:.2f}"
        if "real_xy" in item:
            rx, ry = item["real_xy"]
            label = f"({rx:.2f}m, {ry:.2f}m)"

        cv2.putText(
            frame, label, (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2
        )