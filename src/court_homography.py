import json
from pathlib import Path

import cv2
import numpy as np

# Kích thước sân cầu lông đánh đôi chuẩn BWF (đơn vị: mét)
COURT_WIDTH = 6.10
COURT_LENGTH = 13.40

CORNER_LABELS = [
    "1. Top-Left",
    "2. Top-Right",
    "3. Bottom-Right",
    "4. Bottom-Left",
]


def get_real_court_corners() -> np.ndarray:
    """4 góc sân thực theo đúng thứ tự: Trên-Trái, Trên-Phải, Dưới-Phải, Dưới-Trái."""
    return np.array(
        [
            [0.0, 0.0],
            [COURT_WIDTH, 0.0],
            [COURT_WIDTH, COURT_LENGTH],
            [0.0, COURT_LENGTH],
        ],
        dtype=np.float32,
    )


def select_court_corners(frame: np.ndarray, save_path: str | Path | None = None) -> np.ndarray:
    """Mở cửa sổ click chọn 4 góc sân. Tự co giãn nếu video quá lớn và quy đổi ngược tọa độ."""
    h, w = frame.shape[:2]
    scale = min(1280 / w, 720 / h, 1.0)
    disp_w, disp_h = int(w * scale), int(h * scale)

    points: list[list[float]] = []
    window_name = "Chon 4 goc san (ENTER: xac nhan | R: chon lai | Q: huy)"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            # Quy đổi tọa độ click từ cửa sổ hiển thị về kích thước frame gốc
            points.append([x / scale, y / scale])

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            vis = cv2.resize(frame, (disp_w, disp_h)) if scale < 1.0 else frame.copy()

            # Vẽ các điểm đã chọn và khung nối tạm
            scaled_pts = [(int(px * scale), int(py * scale)) for px, py in points]
            for i, pt in enumerate(scaled_pts):
                cv2.circle(vis, pt, 6, (0, 255, 255), -1)
                cv2.putText(
                    vis,
                    CORNER_LABELS[i],
                    (pt[0] + 8, pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )
            if len(scaled_pts) >= 2:
                cv2.polylines(
                    vis,
                    [np.array(scaled_pts, dtype=np.int32)],
                    isClosed=(len(scaled_pts) == 4),
                    color=(0, 255, 0),
                    thickness=2,
                )

            if len(points) < 4:
                guide = f"Click: {CORNER_LABELS[len(points)]} | R: Reset | Q: Quit"
            else:
                guide = "Du 4 goc! Nhan ENTER/SPACE de xac nhan | R: Reset"

            cv2.rectangle(vis, (10, 10), (min(disp_w - 10, 620), 46), (0, 0, 0), -1)
            cv2.putText(
                vis, guide, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )

            cv2.imshow(window_name, vis)
            key = cv2.waitKey(20) & 0xFF

            if key in (13, 32) and len(points) == 4:  # ENTER hoặc SPACE
                break
            if key == ord("r"):
                points.clear()
            elif key in (ord("q"), 27):  # Q hoặc ESC
                raise RuntimeError("Đã hủy thao tác chọn 4 góc sân.")
    finally:
        cv2.destroyWindow(window_name)

    corners = np.array(points, dtype=np.float32)
    if save_path is not None:
        save_corners(corners, save_path)
    return corners


def save_corners(corners: np.ndarray, save_path: str | Path) -> None:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "corners": corners.tolist(),
        "court_width_m": COURT_WIDTH,
        "court_length_m": COURT_LENGTH,
        "order": CORNER_LABELS,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_corners(json_path: str | Path) -> np.ndarray:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    corners = np.array(data["corners"], dtype=np.float32)
    if corners.shape != (4, 2):
        raise ValueError("File góc sân không hợp lệ (cần đúng 4 điểm [x, y]).")
    return corners


def compute_homography(src_corners: np.ndarray) -> np.ndarray:
    """Tính ma trận Homography H: ảnh pixel -> mặt phẳng sân thực (mét)."""
    dst_corners = get_real_court_corners()
    H, _ = cv2.findHomography(src_corners.astype(np.float32), dst_corners)
    if H is None:
        raise ValueError("Không thể tính ma trận Homography từ 4 điểm đã chọn.")
    return H


def pixel_to_court(H: np.ndarray, points_px: list[tuple[float, float]]) -> np.ndarray:
    """Chiếu danh sách điểm bàn chân (u, v) pixel sang tọa độ thực (X, Y) tính bằng mét."""
    if not points_px:
        return np.empty((0, 2), dtype=np.float32)
    pts = np.array([points_px], dtype=np.float32)
    transformed = cv2.perspectiveTransform(pts, H)
    return transformed[0]


def is_within_margin(x: float, y: float, margin: float = 0.8) -> bool:
    """Giữ lại VĐV đứng sát ngoài biên sân, loại bỏ khán giả/trọng tài ở xa."""
    return (-margin <= x <= COURT_WIDTH + margin) and (-margin <= y <= COURT_LENGTH + margin)


def is_inside_court(x: float, y: float) -> bool:
    return (0.0 <= x <= COURT_WIDTH) and (0.0 <= y <= COURT_LENGTH)


def draw_court_overlay(frame: np.ndarray, corners: np.ndarray) -> None:
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
    for i, (px, py) in enumerate(corners):
        cv2.circle(frame, (int(px), int(py)), 5, (0, 255, 255), -1)
        cv2.putText(
            frame, f"C{i+1}", (int(px) + 6, int(py) - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2
        )