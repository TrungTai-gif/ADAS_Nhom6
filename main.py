from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from ultralytics import YOLO


NAMES: Dict[int, str] = {
    0: "traffic light",
    1: "traffic sign",
    2: "car",
    3: "person",
    4: "bus",
    5: "truck",
    6: "rider",
    7: "bike",
    8: "motor",
    9: "train",
}


REAL_WIDTH_M: Dict[str, float] = {
    # Rough average widths (meters) for single-camera monocular estimation
    "person": 0.45,
    "rider": 0.60,
    "bike": 0.60,
    "motor": 0.80,
    "car": 1.80,
    "bus": 2.55,
    "truck": 2.55,
    "train": 2.80,
}

WARN_DISTANCE_M: Dict[str, float] = {
    "person": 10.0,
    "rider": 12.0,
    "bike": 12.0,
    "motor": 15.0,
    "car": 18.0,
    "bus": 22.0,
    "truck": 22.0,
    "train": 30.0,
}


@dataclass(frozen=True)
class Det:
    cls_id: int
    name: str
    conf: float
    xyxy: Tuple[int, int, int, int]
    distance_m: Optional[float] = None


def parse_source(src: str) -> Union[int, str]:
    # allow "0" -> webcam index
    try:
        return int(src)
    except ValueError:
        return src


def focal_px_from_hfov(frame_w: int, hfov_deg: float) -> float:
    # focal = (w/2)/tan(HFOV/2)
    hfov_rad = math.radians(max(1e-3, min(179.0, hfov_deg)))
    return (frame_w / 2.0) / math.tan(hfov_rad / 2.0)


def estimate_distance_m(
    *,
    label: str,
    bbox_w_px: int,
    focal_px: float,
) -> Optional[float]:
    if bbox_w_px <= 1:
        return None
    real_w = REAL_WIDTH_M.get(label)
    if not real_w:
        return None
    return (real_w * focal_px) / float(bbox_w_px)


def clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w - 1, x2))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return x1, y1, x2, y2


def draw_label(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    *,
    fg: Tuple[int, int, int] = (255, 255, 255),
    bg: Tuple[int, int, int] = (0, 0, 0),
    scale: float = 0.6,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    cv2.rectangle(img, (x, y - th - baseline - 4), (x + tw + 6, y + 2), bg, -1)
    cv2.putText(img, text, (x + 3, y - 3), font, scale, fg, thickness, cv2.LINE_AA)


def overlay_notification_panel(
    frame: np.ndarray,
    *,
    fps: float,
    sign_crop: Optional[np.ndarray],
    warnings: List[str],
) -> None:
    h, w = frame.shape[:2]
    panel_w = int(w * 0.38)
    panel_h = int(h * 0.42)
    x0, y0 = 10, 10

    # background (blend only ROI to avoid full-frame copies on 4K)
    x1 = min(w, x0 + panel_w)
    y1 = min(h, y0 + panel_h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    overlay = roi.copy()
    cv2.rectangle(overlay, (0, 0), (x1 - x0, y1 - y0), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, roi, 0.45, 0.0, dst=roi)

    # header
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + 32), (10, 10, 10), -1)
    draw_label(frame, f"FPS: {fps:.2f}", (x0 + 8, y0 + 26), bg=(10, 10, 10))

    # traffic sign thumbnail
    thumb_y = y0 + 42
    thumb_h = int(panel_h * 0.55)
    thumb_w = panel_w - 16
    cv2.rectangle(frame, (x0 + 8, thumb_y), (x0 + 8 + thumb_w, thumb_y + thumb_h), (40, 40, 40), 1)

    if sign_crop is not None and sign_crop.size > 0:
        crop = sign_crop
        # fit into thumbnail
        ch, cw = crop.shape[:2]
        if ch > 0 and cw > 0:
            scale = min(thumb_w / cw, thumb_h / ch)
            new_w, new_h = max(1, int(cw * scale)), max(1, int(ch * scale))
            crop_rs = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
            # paste centered
            px = x0 + 8 + (thumb_w - new_w) // 2
            py = thumb_y + (thumb_h - new_h) // 2
            frame[py : py + new_h, px : px + new_w] = crop_rs
            draw_label(frame, "TRAFFIC SIGN", (x0 + 12, thumb_y + 20), bg=(0, 90, 180))
    else:
        draw_label(frame, "TRAFFIC SIGN: (none)", (x0 + 12, thumb_y + 24), bg=(40, 40, 40))

    # warnings
    wy = thumb_y + thumb_h + 22
    draw_label(frame, "WARNINGS", (x0 + 12, wy), bg=(0, 0, 120))
    wy += 18

    if not warnings:
        draw_label(frame, "No close objects", (x0 + 12, wy + 18), bg=(30, 60, 30))
        return

    # show up to 6 warnings
    for msg in warnings[:6]:
        wy += 22
        draw_label(frame, msg, (x0 + 12, wy), bg=(0, 0, 180))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default="best (2).pt", help="path to .pt model")
    ap.add_argument("--source", type=str, default="0", help="webcam index (e.g. 0) or video path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--hfov", type=float, default=90.0, help="approx camera horizontal FOV in degrees")
    ap.add_argument("--show", action="store_true", help="show window")
    ap.add_argument("--save", type=str, default="", help="optional output video path (.mp4/.avi)")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Model not found: {weights.resolve()}")

    model = YOLO(str(weights))

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    writer: Optional[cv2.VideoWriter] = None
    last_sign_crop: Optional[np.ndarray] = None

    # FPS smoothing
    last_t = time.perf_counter()
    fps_ema = 0.0
    alpha = 0.12

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        h, w = frame.shape[:2]
        focal_px = focal_px_from_hfov(w, args.hfov)

        # Inference
        results = model.predict(
            source=frame,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            verbose=False,
        )

        dets: List[Det] = []
        warnings: List[str] = []

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()

            # pick the best traffic sign for thumbnail (highest conf, largest area)
            best_sign_idx = -1
            best_sign_score = -1.0

            for i in range(len(xyxy)):
                cls_id = int(cls[i])
                name = NAMES.get(cls_id, str(cls_id))
                x1, y1, x2, y2 = xyxy[i].tolist()
                x1i, y1i, x2i, y2i = clamp_box(int(x1), int(y1), int(x2), int(y2), w, h)
                bw = max(1, x2i - x1i)
                dist = estimate_distance_m(label=name, bbox_w_px=bw, focal_px=focal_px)

                dets.append(
                    Det(
                        cls_id=cls_id,
                        name=name,
                        conf=float(conf[i]),
                        xyxy=(x1i, y1i, x2i, y2i),
                        distance_m=dist,
                    )
                )

                # update sign thumbnail candidate
                if name == "traffic sign":
                    area = float((x2i - x1i) * (y2i - y1i))
                    score = float(conf[i]) * (1.0 + 0.000001 * area)
                    if score > best_sign_score:
                        best_sign_score = score
                        best_sign_idx = i

            if best_sign_idx >= 0:
                x1, y1, x2, y2 = xyxy[best_sign_idx].tolist()
                x1i, y1i, x2i, y2i = clamp_box(int(x1), int(y1), int(x2), int(y2), w, h)
                last_sign_crop = frame[y1i:y2i, x1i:x2i].copy()

        # Build warnings for close objects (vehicles + people)
        for d in dets:
            if d.name not in WARN_DISTANCE_M:
                continue
            if d.distance_m is None:
                continue
            thr = WARN_DISTANCE_M[d.name]
            if d.distance_m < thr:
                warnings.append(f"Too close: {d.name} ~ {d.distance_m:.1f} m")

        # Draw detections
        for d in dets:
            x1, y1, x2, y2 = d.xyxy
            is_warn = d.distance_m is not None and d.name in WARN_DISTANCE_M and d.distance_m < WARN_DISTANCE_M[d.name]
            color = (0, 0, 255) if is_warn else (0, 200, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{d.name} {d.conf:.2f}"
            if d.distance_m is not None and d.name in REAL_WIDTH_M:
                label += f" | {d.distance_m:.1f}m"
            draw_label(frame, label, (x1, max(16, y1)), bg=color)

        # FPS update
        now = time.perf_counter()
        dt = max(1e-6, now - last_t)
        last_t = now
        inst_fps = 1.0 / dt
        fps_ema = inst_fps if fps_ema <= 0.0 else (1 - alpha) * fps_ema + alpha * inst_fps

        # notification panel
        overlay_notification_panel(frame, fps=fps_ema, sign_crop=last_sign_crop, warnings=warnings)

        # init writer lazily after we know frame size
        if args.save and writer is None:
            out_path = Path(args.save)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*("mp4v" if out_path.suffix.lower() == ".mp4" else "XVID"))
            writer = cv2.VideoWriter(str(out_path), fourcc, 30.0, (w, h))
            if not writer.isOpened():
                writer = None
                raise RuntimeError(f"Cannot open writer: {out_path.resolve()}")

        if writer is not None:
            writer.write(frame)

        if args.show or not args.save:
            cv2.imshow("ADAS5", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

