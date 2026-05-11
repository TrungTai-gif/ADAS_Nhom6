from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Generator, Optional, List

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    flash,
    redirect,
    render_template_string,
    request,
    url_for,
)

from main import (  # reuse detection pipeline pieces
    YOLO,
    NAMES,
    REAL_WIDTH_M,
    WARN_DISTANCE_M,
    Det,
    clamp_box,
    estimate_distance_m,
    overlay_notification_panel,
    parse_source,
    focal_px_from_hfov,
)


app = Flask(__name__)
app.secret_key = "adas5-demo"  # for flash messages

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

LATEST_VIDEO: Optional[Path] = None


INDEX_HTML = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>ADAS5 Web Demo</title>
    <style>
      body { font-family: system-ui, sans-serif; margin: 0; background: #111; color: #eee; }
      header { padding: 12px 20px; background: #181818; border-bottom: 1px solid #333; }
      h1 { font-size: 20px; margin: 0; }
      main { padding: 16px 20px; display: flex; gap: 18px; align-items: flex-start; min-height: calc(100vh - 74px); box-sizing: border-box; }
      .panel { background: #1b1b1b; border-radius: 8px; padding: 14px 16px; box-shadow: 0 0 0 1px #2a2a2a; }
      .left { width: 290px; }
      .right { flex: 1; display: flex; align-items: center; justify-content: center; overflow: hidden; }
      .viewer {
        width: min(100%, 1200px);
        aspect-ratio: 16 / 9;
        max-height: calc(100vh - 130px);
        background: #000;
        border-radius: 8px;
        border: 1px solid #333;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
      }
      label { font-size: 13px; }
      input[type=file] { margin-top: 8px; color: #ccc; }
      button { margin-top: 12px; padding: 8px 16px; border-radius: 999px; border: none; cursor: pointer; background: #26a269; color: #fff; font-weight: 600; font-size: 13px; }
      button:disabled { background: #444; cursor: default; }
      .hint { font-size: 12px; color: #aaa; margin-top: 8px; line-height: 1.4; }
      .msg { font-size: 13px; margin-bottom: 6px; color: #ffb86c; }
      img.stream {
        width: 100%;
        height: 100%;
        object-fit: contain;
        border-radius: 8px;
        background: #000;
      }
      .placeholder { color: #555; font-size: 13px; text-align: center; }
      a { color: #5dc9ff; }
    </style>
  </head>
  <body>
    <header>
      <h1>ADAS5 Web Demo - YOLO + Distance Warning</h1>
    </header>
    <main>
      <section class="panel left">
        {% with messages = get_flashed_messages() %}
          {% if messages %}
            {% for m in messages %}
              <div class="msg">{{ m }}</div>
            {% endfor %}
          {% endif %}
        {% endwith %}
        <form method="post" enctype="multipart/form-data">
          <label for="video">Chọn video (MP4/AVI):</label><br />
          <input id="video" type="file" name="video" accept="video/*" required />
          <button type="submit">Upload &amp; Play</button>
        </form>
        <div class="hint">
          - Sau khi upload, video sẽ được xử lý và stream từng frame theo thời gian thực.<br/>
          - Trình duyệt sẽ mở luồng tại <code>/stream</code>.<br/>
          - Nếu video dài/4K thì FPS có thể thấp tuỳ cấu hình máy.
        </div>
      </section>
      <section class="panel right">
        <div class="viewer">
          {% if has_video %}
            <img class="stream" src="{{ url_for('stream') }}" alt="ADAS stream" />
          {% else %}
            <div class="placeholder">
              Chưa có video. Hãy chọn file ở panel bên trái rồi bấm "Upload &amp; Play".
            </div>
          {% endif %}
        </div>
      </section>
    </main>
  </body>
</html>
"""


def detection_stream(
    video_path: Path,
    *,
    weights: Path = Path("best (2).pt"),
    imgsz: int = 640,
    conf: float = 0.35,
    iou: float = 0.45,
    hfov: float = 90.0,
) -> Generator[bytes, None, None]:
    if not video_path.exists() or not weights.exists():
        return

    try:
        model = YOLO(str(weights))
    except Exception:
        return

    cap = cv2.VideoCapture(str(parse_source(str(video_path))))
    if not cap.isOpened():
        return

    # fallback frame when something goes wrong (prevents Flask returning 500)
    error_frame = None

    last_sign_crop = None
    last_t = time.perf_counter()
    fps_ema = 0.0
    alpha = 0.12

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            try:
                h, w = frame.shape[:2]
                focal_px = focal_px_from_hfov(w, hfov)

                results = model.predict(
                    source=frame,
                    imgsz=imgsz,
                    conf=conf,
                    iou=iou,
                    verbose=False,
                )
            except Exception as e:
                if error_frame is None:
                    error_frame = np.zeros((240, 420, 3), dtype=np.uint8)
                    cv2.putText(
                        error_frame,
                        f"ERROR: {type(e).__name__}",
                        (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                ok2, buf = cv2.imencode(".jpg", error_frame)
                if ok2:
                    frame_bytes = buf.tobytes()
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                    )
                break

            dets: List[Det] = []
            warnings: List[str] = []

            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                cls = boxes.cls.cpu().numpy().astype(int)
                conf_arr = boxes.conf.cpu().numpy()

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
                            conf=float(conf_arr[i]),
                            xyxy=(x1i, y1i, x2i, y2i),
                            distance_m=dist,
                        )
                    )

                    if name == "traffic sign":
                        area = float((x2i - x1i) * (y2i - y1i))
                        score = float(conf_arr[i]) * (1.0 + 0.000001 * area)
                        if score > best_sign_score:
                            best_sign_score = score
                            best_sign_idx = i

                if best_sign_idx >= 0:
                    x1, y1, x2, y2 = xyxy[best_sign_idx].tolist()
                    x1i, y1i, x2i, y2i = clamp_box(int(x1), int(y1), int(x2), int(y2), w, h)
                    last_sign_crop = frame[y1i:y2i, x1i:x2i].copy()

            for d in dets:
                if d.name not in WARN_DISTANCE_M:
                    continue
                if d.distance_m is None:
                    continue
                thr = WARN_DISTANCE_M[d.name]
                if d.distance_m < thr:
                    warnings.append(f"Too close: {d.name} ~ {d.distance_m:.1f} m")

            for d in dets:
                x1, y1, x2, y2 = d.xyxy
                is_warn = (
                    d.distance_m is not None
                    and d.name in WARN_DISTANCE_M
                    and d.distance_m < WARN_DISTANCE_M[d.name]
                )
                color = (0, 0, 255) if is_warn else (0, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{d.name} {d.conf:.2f}"
                if d.distance_m is not None and d.name in REAL_WIDTH_M:
                    label += f" | {d.distance_m:.1f}m"

                from main import draw_label  # local import to avoid circular issues

                draw_label(frame, label, (x1, max(16, y1)), bg=color)

            now = time.perf_counter()
            dt = max(1e-6, now - last_t)
            last_t = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema <= 0.0 else (1 - alpha) * fps_ema + alpha * inst_fps

            overlay_notification_panel(frame, fps=fps_ema, sign_crop=last_sign_crop, warnings=warnings)

            ok2, buf = cv2.imencode(".jpg", frame)
            if not ok2:
                continue

            frame_bytes = buf.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
    finally:
        cap.release()


@app.route("/", methods=["GET", "POST"])
def index():
    global LATEST_VIDEO
    if request.method == "POST":
        file = request.files.get("video")
        if not file or not file.filename:
            flash("Vui lòng chọn file video.")
            return redirect(url_for("index"))
        filename = os.path.basename(file.filename)
        save_path = UPLOAD_DIR / filename
        file.save(save_path)
        LATEST_VIDEO = save_path
        flash(f"Đã upload: {filename}")
        return redirect(url_for("index"))

    has_video = LATEST_VIDEO is not None and LATEST_VIDEO.exists()
    return render_template_string(INDEX_HTML, has_video=has_video)


@app.route("/process", methods=["GET", "POST"])
def process():
    """
    Compatibility endpoint.
    If your frontend/button posts to `/process`, we handle it the same as `/`.
    """
    global LATEST_VIDEO
    if request.method == "POST":
        file = request.files.get("video")
        if not file or not file.filename:
            flash("Vui lòng chọn file video.")
            return redirect(url_for("process"))
        filename = os.path.basename(file.filename)
        save_path = UPLOAD_DIR / filename
        file.save(save_path)
        LATEST_VIDEO = save_path
        flash(f"Đã upload: {filename}")
        return redirect(url_for("index"))

    # GET /process: just redirect to the main page
    return redirect(url_for("index"))


@app.route("/stream")
def stream():
    if LATEST_VIDEO is None or not LATEST_VIDEO.exists():
        return Response("No video uploaded.", status=400)

    return Response(
        detection_stream(LATEST_VIDEO),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    # Run: python web_app.py, then open http://127.0.0.1:5000
    # use_reloader=False để tránh spawn nhiều process khi chạy trên Windows.
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True, use_reloader=False)

