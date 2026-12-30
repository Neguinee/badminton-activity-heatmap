import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # Tránh xung đột giao diện với cửa sổ OpenCV
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter

from court_homography import COURT_LENGTH, COURT_WIDTH

NET_Y = COURT_LENGTH / 2.0        # 6.70 m
SINGLES_MARGIN = 0.46             # Biên đơn cách biên đôi 0.46 m
SHORT_SERVICE_DIST = 1.98         # Vạch giao cầu ngắn cách lưới 1.98 m
DOUBLES_LONG_SERVICE = 0.76       # Vạch giao cầu dài đánh đôi cách cuối sân 0.76 m


def draw_badminton_court(ax: plt.Axes, line_color: str = "white", lw: float = 1.8) -> None:
    """Vẽ đầy đủ các đường kẻ sân cầu lông chuẩn BWF."""
    # Khung biên đôi ngoài cùng
    ax.add_patch(Rectangle((0, 0), COURT_WIDTH, COURT_LENGTH, fill=False, edgecolor=line_color, lw=lw, zorder=3))

    # Hai đường biên dọc đánh đơn
    ax.plot([SINGLES_MARGIN, SINGLES_MARGIN], [0, COURT_LENGTH], color=line_color, lw=lw, zorder=3)
    ax.plot([COURT_WIDTH - SINGLES_MARGIN, COURT_WIDTH - SINGLES_MARGIN], [0, COURT_LENGTH], color=line_color, lw=lw, zorder=3)

    # Hai vạch giao cầu dài đánh đôi
    ax.plot([0, COURT_WIDTH], [DOUBLES_LONG_SERVICE, DOUBLES_LONG_SERVICE], color=line_color, lw=lw, zorder=3)
    ax.plot([0, COURT_WIDTH], [COURT_LENGTH - DOUBLES_LONG_SERVICE, COURT_LENGTH - DOUBLES_LONG_SERVICE], color=line_color, lw=lw, zorder=3)

    # Hai vạch giao cầu ngắn
    short_far = NET_Y - SHORT_SERVICE_DIST
    short_near = NET_Y + SHORT_SERVICE_DIST
    ax.plot([0, COURT_WIDTH], [short_far, short_far], color=line_color, lw=lw, zorder=3)
    ax.plot([0, COURT_WIDTH], [short_near, short_near], color=line_color, lw=lw, zorder=3)

    # Đường giữa sân chia ô giao cầu
    mid_x = COURT_WIDTH / 2.0
    ax.plot([mid_x, mid_x], [0, short_far], color=line_color, lw=lw, zorder=3)
    ax.plot([mid_x, mid_x], [short_near, COURT_LENGTH], color=line_color, lw=lw, zorder=3)

    # Lưới
    ax.plot([-0.2, COURT_WIDTH + 0.2], [NET_Y, NET_Y], color="#ffeb3b", lw=lw + 1.0, ls="--", zorder=4)


def save_heatmap(
    points_xy: np.ndarray,
    out_path: str | Path,
    title: str = "Heatmap vùng hoạt động VĐV cầu lông (10 phút)",
    margin: float = 0.8,
    bins_x: int = 120,
    bins_y: int = 260,
    sigma: float = 4.0,
) -> None:
    """Sinh và lưu ảnh heatmap chuẩn hóa lên mặt sân BWF."""
    x_min, x_max = -margin, COURT_WIDTH + margin
    y_min, y_max = -margin, COURT_LENGTH + margin

    xs = points_xy[:, 0]
    ys = points_xy[:, 1]

    H, _, _ = np.histogram2d(xs, ys, bins=[bins_x, bins_y], range=[[x_min, x_max], [y_min, y_max]])
    H_smooth = gaussian_filter(H.T, sigma=sigma)

    max_val = float(H_smooth.max())
    H_norm = H_smooth / max_val if max_val > 0 else H_smooth
    H_masked = np.ma.masked_where(H_norm < 0.03, H_norm)

    fig, ax = plt.subplots(figsize=(6.5, 10.5))
    ax.set_facecolor("#2b6e4e")

    img = ax.imshow(
        H_masked,
        origin="lower",
        extent=[x_min, x_max, y_min, y_max],
        cmap="jet",
        alpha=0.75,
        vmin=0.0,
        vmax=1.0,
        zorder=2,
    )
    draw_badminton_court(ax)

    cbar = fig.colorbar(img, ax=ax, fraction=0.036, pad=0.04)
    cbar.set_label("Mật độ hoạt động chuẩn hóa (0 - 1)")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_max, y_min)  # Đảo trục Y để khớp góc nhìn camera (gần trên cùng là y=0)
    ax.set_aspect("equal")
    ax.set_xlabel("Chiều rộng sân (m)")
    ax.set_ylabel("Chiều dài sân (m)")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def compute_zone_stats(points_xy: np.ndarray, save_path: str | Path | None = None) -> dict:
    """Tính tỷ lệ % thời gian hoạt động theo nửa sân và 3 vùng (trên lưới / giữa / cuối sân)."""
    def pct(count: int, total: int) -> float:
        return round(100.0 * count / total, 2) if total > 0 else 0.0

    def summarize_half(pts: np.ndarray) -> dict:
        n = len(pts)
        if n == 0:
            return {"samples": 0, "front_pct": 0.0, "mid_pct": 0.0, "back_pct": 0.0, "left_pct": 0.0, "right_pct": 0.0}
        dist_net = np.abs(pts[:, 1] - NET_Y)
        front = int(np.sum(dist_net < SHORT_SERVICE_DIST))
        mid = int(np.sum((dist_net >= SHORT_SERVICE_DIST) & (dist_net < 4.50)))
        back = int(np.sum(dist_net >= 4.50))
        left = int(np.sum(pts[:, 0] < COURT_WIDTH / 2.0))
        right = n - left
        return {
            "samples": n,
            "front_pct": pct(front, n),
            "mid_pct": pct(mid, n),
            "back_pct": pct(back, n),
            "left_pct": pct(left, n),
            "right_pct": pct(right, n),
        }

    in_mask = (
        (points_xy[:, 0] >= 0.0) & (points_xy[:, 0] <= COURT_WIDTH)
        & (points_xy[:, 1] >= 0.0) & (points_xy[:, 1] <= COURT_LENGTH)
    )
    in_pts = points_xy[in_mask]
    far_pts = in_pts[in_pts[:, 1] < NET_Y]
    near_pts = in_pts[in_pts[:, 1] >= NET_Y]

    stats = {
        "total_samples": int(len(points_xy)),
        "in_court_samples": int(len(in_pts)),
        "far_half": summarize_half(far_pts),
        "near_half": summarize_half(near_pts),
    }

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


class LiveHeatmap:
    """Mini heatmap cộng dồn theo thời gian thực để vẽ lên góc video demo."""

    def __init__(self, width: int = 160, height: int = 310, margin: float = 0.8):
        self.width = width
        self.height = height
        self.margin = margin
        self.x_min, self.x_max = -margin, COURT_WIDTH + margin
        self.y_min, self.y_max = -margin, COURT_LENGTH + margin
        self.acc = np.zeros((height, width), dtype=np.float32)

        self.base_court = np.full((height, width, 3), (78, 110, 43), dtype=np.uint8)
        self._draw_lines(self.base_court)

    def _to_px(self, x: float, y: float) -> tuple[int, int]:
        px = int(round((x - self.x_min) / (self.x_max - self.x_min) * (self.width - 1)))
        py = int(round((y - self.y_min) / (self.y_max - self.y_min) * (self.height - 1)))
        return px, py

    def _draw_lines(self, img: np.ndarray) -> None:
        white = (255, 255, 255)
        cv2.rectangle(img, self._to_px(0, 0), self._to_px(COURT_WIDTH, COURT_LENGTH), white, 1)
        cv2.line(img, self._to_px(SINGLES_MARGIN, 0), self._to_px(SINGLES_MARGIN, COURT_LENGTH), white, 1)
        cv2.line(img, self._to_px(COURT_WIDTH - SINGLES_MARGIN, 0), self._to_px(COURT_WIDTH - SINGLES_MARGIN, COURT_LENGTH), white, 1)
        cv2.line(img, self._to_px(0, NET_Y - SHORT_SERVICE_DIST), self._to_px(COURT_WIDTH, NET_Y - SHORT_SERVICE_DIST), white, 1)
        cv2.line(img, self._to_px(0, NET_Y + SHORT_SERVICE_DIST), self._to_px(COURT_WIDTH, NET_Y + SHORT_SERVICE_DIST), white, 1)
        cv2.line(img, self._to_px(0, DOUBLES_LONG_SERVICE), self._to_px(COURT_WIDTH, DOUBLES_LONG_SERVICE), white, 1)
        cv2.line(img, self._to_px(0, COURT_LENGTH - DOUBLES_LONG_SERVICE), self._to_px(COURT_WIDTH, COURT_LENGTH - DOUBLES_LONG_SERVICE), white, 1)
        cv2.line(img, self._to_px(COURT_WIDTH / 2.0, 0), self._to_px(COURT_WIDTH / 2.0, NET_Y - SHORT_SERVICE_DIST), white, 1)
        cv2.line(img, self._to_px(COURT_WIDTH / 2.0, NET_Y + SHORT_SERVICE_DIST), self._to_px(COURT_WIDTH / 2.0, COURT_LENGTH), white, 1)
        cv2.line(img, self._to_px(0, NET_Y), self._to_px(COURT_WIDTH, NET_Y), (0, 235, 255), 2)

    def update(self, real_points: list[tuple[float, float]]) -> None:
        for rx, ry in real_points:
            px, py = self._to_px(rx, ry)
            if 0 <= px < self.width and 0 <= py < self.height:
                self.acc[py, px] += 1.0

    def render(self) -> np.ndarray:
        blurred = cv2.GaussianBlur(self.acc, (0, 0), sigmaX=7)
        max_val = float(blurred.max())
        if max_val <= 0:
            return self.base_court.copy()

        norm = (blurred / max_val * 255.0).astype(np.uint8)
        color_map = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

        out = self.base_court.copy()
        mask = norm > 10
        if np.any(mask):
            out[mask] = (0.35 * out[mask] + 0.65 * color_map[mask]).astype(np.uint8)
        self._draw_lines(out)
        return out