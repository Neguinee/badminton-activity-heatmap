import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from court_homography import (
    COURT_LENGTH,
    COURT_WIDTH,
    compute_homography,
    draw_court_overlay,
    is_inside_court,
    is_within_margin,
    load_corners,
    pixel_to_court,
    select_court_corners,
)
from detector import PlayerDetector, draw_detections
from heatmap import LiveHeatmap, compute_zone_stats, save_heatmap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tạo heatmap vùng hoạt động VĐV cầu lông.")
    parser.add_argument("--video", required=True, help="Đường dẫn video trận đấu đầu vào.")
    parser.add_argument("--weights", default="weights/best.pt", help="Đường dẫn model đã train.")
    parser.add_argument("--corners", default="outputs/court_corners.json", help="File JSON lưu 4 góc sân.")
    parser.add_argument("--reselect", action="store_true", help="Bắt buộc chọn lại 4 góc sân.")
    parser.add_argument("--duration", type=float, default=600.0, help="Thời lượng thống kê (giây, mặc định 600s = 10 phút).")
    parser.add_argument("--frame-step", type=int, default=2, help="Xử lý 1 frame sau mỗi N frame (mặc định 2).")
    parser.add_argument("--conf", type=float, default=0.35, help="Ngưỡng confidence của detector.")
    parser.add_argument("--margin", type=float, default=0.8, help="Biên mở rộng ngoài vạch sân (mét).")
    parser.add_argument("--output-dir", default="outputs", help="Thư mục lưu kết quả.")
    parser.add_argument("--save-video", action="store_true", help="Xuất video demo đã vẽ bbox + mini heatmap.")
    parser.add_argument("--max-demo-sec", type=float, default=90.0, help="Giới hạn thời lượng video demo (giây).")
    parser.add_argument("--show", action="store_true", help="Hiện cửa sổ xem trực tiếp (nhấn Q để dừng).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    max_frame_idx = int(args.duration * fps) if args.duration > 0 else None
    frame_step = max(1, args.frame_step)

    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Video rỗng hoặc không đọc được frame đầu tiên.")

    # Bước 1: Chọn hoặc nạp lại 4 góc sân & tính Homography
    corners_path = Path(args.corners)
    if corners_path.exists() and not args.reselect:
        corners = load_corners(corners_path)
        print(f"[INFO] Đã nạp 4 góc sân từ: {corners_path}")
    else:
        print("[INFO] Hãy click chọn 4 góc sân: Trên-Trái -> Trên-Phải -> Dưới-Phải -> Dưới-Trái.")
        corners = select_court_corners(frame, save_path=corners_path)
        print(f"[INFO] Đã lưu 4 góc sân tại: {corners_path}")

    H = compute_homography(corners)

    # Bước 2: Nạp model phát hiện VĐV (object detection tự train)
    detector = PlayerDetector(weights_path=args.weights, conf=args.conf)

    h, w = frame.shape[:2]
    mini_h = min(320, max(120, h - 40))
    mini_w = int(mini_h * (COURT_WIDTH + 2 * args.margin) / (COURT_LENGTH + 2 * args.margin))
    live_hm = LiveHeatmap(width=mini_w, height=mini_h, margin=args.margin)

    writer = None
    writer_fps = max(1.0, fps / frame_step)
    max_demo_frames = int(args.max_demo_sec * writer_fps)
    demo_path = out_dir / "demo_annotated.mp4"
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(demo_path), fourcc, writer_fps, (w, h))

    all_points: list[tuple[float, float]] = []
    csv_rows: list[list] = []
    frame_idx = 0
    saved_demo_frames = 0

    try:
        while ret:
            if max_frame_idx is not None and frame_idx >= max_frame_idx:
                break

            if frame_idx % frame_step == 0:
                time_sec = frame_idx / fps
                detections = detector.detect(frame)
                feet_px = [d["foot"] for d in detections]
                feet_real = pixel_to_court(H, feet_px)

                valid_items: list[dict] = []
                valid_real_pts: list[tuple[float, float]] = []

                for det, (rx, ry) in zip(detections, feet_real):
                    rx_f, ry_f = float(rx), float(ry)
                    if is_within_margin(rx_f, ry_f, margin=args.margin):
                        det["real_xy"] = (rx_f, ry_f)
                        valid_items.append(det)
                        valid_real_pts.append((rx_f, ry_f))
                        all_points.append((rx_f, ry_f))

                        court_half = "far" if ry_f < COURT_LENGTH / 2.0 else "near"
                        in_court = 1 if is_inside_court(rx_f, ry_f) else 0
                        fx, fy = det["foot"]
                        csv_rows.append(
                            [frame_idx, round(time_sec, 3), round(fx, 1), round(fy, 1), round(rx_f, 3), round(ry_f, 3), court_half, in_court]
                        )

                live_hm.update(valid_real_pts)

                need_render = args.show or (writer is not None and saved_demo_frames < max_demo_frames)
                if need_render:
                    vis = frame.copy()
                    draw_court_overlay(vis, corners)
                    draw_detections(vis, valid_items)

                    mm, ss = divmod(int(time_sec), 60)
                    tot_mm, tot_ss = divmod(int(args.duration), 60)
                    status = f"Time: {mm:02d}:{ss:02d} / {tot_mm:02d}:{tot_ss:02d} | Players: {len(valid_items)}"
                    cv2.rectangle(vis, (10, 10), (430, 44), (0, 0, 0), -1)
                    cv2.putText(vis, status, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    if w >= mini_w + 30 and h >= mini_h + 30:
                        mini_img = live_hm.render()
                        x0, y0 = w - mini_w - 20, 20
                        cv2.rectangle(vis, (x0 - 2, y0 - 2), (x0 + mini_w + 2, y0 + mini_h + 2), (255, 255, 255), 2)
                        vis[y0 : y0 + mini_h, x0 : x0 + mini_w] = mini_img

                    if writer is not None and saved_demo_frames < max_demo_frames:
                        writer.write(vis)
                        saved_demo_frames += 1

                    if args.show:
                        disp = cv2.resize(vis, (1280, int(h * 1280 / w))) if w > 1280 else vis
                        cv2.imshow("Badminton Activity Heatmap", disp)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break

                if frame_idx % (int(fps) * 30 if int(fps) > 0 else 900) == 0:
                    print(f"[PROGRESS] {time_sec:.1f}s | Tổng mẫu tọa độ: {len(all_points)}")

            frame_idx += 1
            ret, frame = cap.read()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if not all_points:
        raise RuntimeError("Không thu được tọa độ VĐV nào. Hãy kiểm tra lại 4 góc sân hoặc ngưỡng --conf.")

    pts_arr = np.array(all_points, dtype=np.float32)

    # Bước 3: Lưu CSV tọa độ
    csv_path = out_dir / "coordinates_10min.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["frame_idx", "time_sec", "foot_px_x", "foot_px_y", "real_x_m", "real_y_m", "court_half", "in_court"])
        csv_writer.writerows(csv_rows)

    # Bước 4: Lưu heatmap + thống kê vùng sân
    heatmap_path = out_dir / "heatmap_10min.png"
    stats_path = out_dir / "zone_stats.json"
    save_heatmap(pts_arr, heatmap_path, margin=args.margin)
    stats = compute_zone_stats(pts_arr, save_path=stats_path)

    print("\n=== HOÀN TẤT ===")
    print(f"- Heatmap:       {heatmap_path}")
    print(f"- Dữ liệu CSV:   {csv_path}")
    print(f"- Thống kê vùng: {stats_path}")
    if args.save_video:
        print(f"- Video demo:    {demo_path} ({saved_demo_frames / writer_fps:.1f}s)")
    print(f"- Tổng mẫu trong sân: {stats['in_court_samples']} / {stats['total_samples']}")


if __name__ == "__main__":
    main()