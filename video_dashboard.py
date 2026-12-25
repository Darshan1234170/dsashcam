import cv2
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

try:
    import winsound
except Exception:
    winsound = None


BASE = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(BASE, "recordings", "dashcam_20261207_173335.mp4")
OUT_DIR = os.path.join(BASE, "video_analysis")
EVENT_DIR = os.path.join(OUT_DIR, "events")
MODEL_DIR = os.path.join(BASE, "models")
NAMES_FILE = os.path.join(MODEL_DIR, "coco.names")
CFG_FILE = os.path.join(MODEL_DIR, "yolov4.cfg")
WEIGHTS_FILE = os.path.join(MODEL_DIR, "yolov4.weights")
INPUT_SIZE = 416
CONF_THRESHOLD = 0.35
NMS_THRESHOLD = 0.40
TARGET_LABELS = {"person", "bicycle", "motorcycle", "car", "truck", "bus"}
BIKE_LABELS = {"bicycle", "motorcycle"}
PORT = 8096
OUTPUT_NAME = os.path.splitext(os.path.basename(INPUT))[0] + "_suspect.mp4"
OUTPUT_PATH = os.path.join(OUT_DIR, OUTPUT_NAME)
SILENT_PATH = os.path.join(OUT_DIR, os.path.splitext(os.path.basename(INPUT))[0] + "_suspect_silent.mp4")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(EVENT_DIR, exist_ok=True)

log = logging.getLogger("video_dashboard")
log.setLevel(logging.INFO)
if not log.handlers:
    handler = logging.FileHandler(os.path.join(OUT_DIR, "dashboard.log"), encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)


def fmt_time(seconds):
    seconds = max(0.0, float(seconds))
    return "%02d:%04.1f" % (int(seconds // 60), seconds % 60)


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.frame = 0
        self.total = 0
        self.percent = 0.0
        self.width = 0
        self.height = 0
        self.done = False
        self.error = None
        self.suspect_active = False
        self.alarm = False
        self.score = 0.0
        self.first_suspect = None
        self.suspect_frames = 0
        self.detections = []
        self.fps_proc = 0.0
        self.elapsed = 0.0
        self.output_path = None
        self.event_path = None
        self.model = "YOLOv4 416"

    def update(self, **kwargs):
        with self.lock:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def snapshot(self):
        with self.lock:
            return {
                "frame": self.frame,
                "total": self.total,
                "percent": round(self.percent, 1),
                "width": self.width,
                "height": self.height,
                "done": self.done,
                "error": self.error,
                "suspect_active": self.suspect_active,
                "alarm": self.alarm,
                "score": round(self.score, 3),
                "first_suspect": self.first_suspect,
                "suspect_frames": self.suspect_frames,
                "detections": self.detections,
                "fps_proc": round(self.fps_proc, 1),
                "elapsed": round(self.elapsed, 1),
                "output_ready": bool(self.output_path and os.path.isfile(self.output_path)),
                "output_name": os.path.basename(self.output_path) if self.output_path else None,
                "event_ready": bool(self.event_path and os.path.isfile(self.event_path)),
                "model": self.model,
            }


state = State()


def load_names():
    with open(NAMES_FILE, encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def load_net(names):
    net = cv2.dnn.readNetFromDarknet(CFG_FILE, WEIGHTS_FILE)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    layer_names = net.getLayerNames()
    out_names = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    net.setInput(cv2.dnn.blobFromImage(
        np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8),
        1 / 255.0, (INPUT_SIZE, INPUT_SIZE), swapRB=True, crop=False))
    net.forward(out_names)
    return net, out_names


def detect(net, out_names, names, frame):
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (INPUT_SIZE, INPUT_SIZE),
                                 swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(out_names)
    boxes, scores, class_ids = [], [], []
    for output in outputs:
        for row in output:
            class_scores = row[5:]
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])
            if score < CONF_THRESHOLD or class_id >= len(names):
                continue
            label = names[class_id]
            if label not in TARGET_LABELS:
                continue
            cx, cy = row[0] * width, row[1] * height
            bw, bh = row[2] * width, row[3] * height
            x = max(0, min(int(cx - bw / 2), width - 2))
            y = max(0, min(int(cy - bh / 2), height - 2))
            bw = max(2, min(int(bw), width - x))
            bh = max(2, min(int(bh), height - y))
            boxes.append([x, y, bw, bh])
            scores.append(score)
            class_ids.append(class_id)
    detections = []
    if boxes:
        picked = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESHOLD, NMS_THRESHOLD)
        for idx in np.array(picked).flatten():
            detections.append({
                "label": names[class_ids[idx]],
                "score": round(float(scores[idx]), 3),
                "box": boxes[idx],
            })
    detections.sort(key=lambda item: -item["score"])
    return detections


def overlap_1d(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def select_suspect(detections, width, height):
    persons = [d for d in detections if d["label"] == "person" and d["score"] >= 0.35]
    bikes = [d for d in detections if d["label"] in BIKE_LABELS and d["score"] >= 0.25]
    best = None
    for person in persons:
        x, y, w, h = person["box"]
        cx, cy = x + w / 2.0, y + h / 2.0
        if cx < 0.28 * width or cx > 0.82 * width:
            continue
        if cy < 0.45 * height:
            continue
        if w < max(24, int(0.02 * width)) or h < max(40, int(0.06 * height)):
            continue
        if w * h > 0.35 * width * height:
            continue
        bike = None
        bike_score = 0.0
        for candidate in bikes:
            bx, by, bw, bh = candidate["box"]
            ix = overlap_1d(x, x + w, bx, bx + bw)
            iy = overlap_1d(y, y + h, by, by + bh)
            intersects = ix * iy > 0.02 * w * h
            near = (bx - 0.2 * bw <= cx <= bx + bw + 0.2 * bw) and \
                   (y + h >= by - 0.3 * bh) and (y <= by + bh)
            if intersects or near:
                if candidate["score"] > bike_score:
                    bike = candidate
                    bike_score = candidate["score"]
        rank = person["score"] + 0.25 * bike_score + (1.0 if bike else 0.0)
        rank += (w * h) / float(width * height) * 2.0
        if best is None or rank > best[0]:
            best = (rank, person, bike)
    if best is None:
        return None
    return best[1], best[2]


def draw_context(frame, detections, suspect):
    suspect_person = suspect[0] if suspect else None
    suspect_bike = suspect[1] if suspect else None
    for det in detections:
        if suspect_person and det is suspect_person:
            continue
        if suspect_bike and det is suspect_bike:
            continue
        x, y, w, h = det["box"]
        label = det["label"]
        if label == "person":
            color = (0, 210, 90)
        elif label in BIKE_LABELS:
            color = (0, 165, 255)
        else:
            color = (255, 170, 60)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        text = "%s %.2f" % (label, det["score"])
        cv2.putText(frame, text, (x, max(14, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def draw_suspect(frame, person, bike):
    x, y, w, h = person["box"]
    if bike is not None:
        bx, by, bw, bh = bike["box"]
        x0 = min(x, bx)
        y0 = min(y, by)
        x1 = max(x + w, bx + bw)
        y1 = max(y + h, by + bh)
    else:
        x0 = x - int(0.08 * w)
        y0 = y
        x1 = x + w + int(0.08 * w)
        y1 = y + h + int(0.35 * h)
    pad = 6
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(frame.shape[1] - 1, x1 + pad)
    y1 = min(frame.shape[0] - 1, y1 + pad)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 255), 4)
    if bike is not None:
        bx, by, bw, bh = bike["box"]
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
    label = "SUSPECT %.2f" % person["score"]
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
    ty = max(0, y0 - th - 12)
    cv2.rectangle(frame, (x0, ty), (min(frame.shape[1] - 1, x0 + tw + 14), ty + th + 10),
                  (0, 0, 220), -1)
    cv2.putText(frame, label, (x0 + 7, ty + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)


def draw_alarm_banner(frame):
    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 48), (0, 0, 180), -1)
    cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)
    cv2.putText(frame, "SUSPECT DETECTED", (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)


def draw_time(frame, seconds, suspect):
    color = (0, 0, 255) if suspect else (240, 240, 240)
    cv2.putText(frame, fmt_time(seconds), (12, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)


def beep():
    if winsound is None:
        return
    try:
        winsound.Beep(1600, 300)
        winsound.Beep(1150, 300)
        winsound.Beep(1600, 450)
    except Exception:
        pass


def mux_audio():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        ffmpeg = os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Microsoft", "WinGet", "Packages",
            "yt-dlp.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe",
            "ffmpeg-N-121583-g4348bde2d2-win64-gpl", "bin", "ffmpeg.exe")
    if not os.path.isfile(ffmpeg):
        return SILENT_PATH
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", SILENT_PATH, "-i", INPUT,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest",
        "-movflags", "+faststart", OUTPUT_PATH,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if result.returncode == 0 and os.path.isfile(OUTPUT_PATH) and os.path.getsize(OUTPUT_PATH) > 0:
            return OUTPUT_PATH
        log.warning("mux failed: %s", (result.stderr or "").strip()[:500])
    except Exception as exc:
        log.warning("mux error: %s", exc)
    return SILENT_PATH


class Processor(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_requested = False

    def run(self):
        cap = cv2.VideoCapture(INPUT)
        if not cap.isOpened():
            state.update(done=True, error="cannot open input video")
            log.error("cannot open input video: %s", INPUT)
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        state.update(width=width, height=height, total=total, model="YOLOv4 416")
        log.info("input: %s %dx%d %.2f fps %d frames", INPUT, width, height, fps, total)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(SILENT_PATH, fourcc, fps, (width, height))
        if not writer.isOpened():
            writer.release()
            state.update(done=True, error="cannot open video writer")
            log.error("cannot open video writer: %s", SILENT_PATH)
            cap.release()
            return

        names = load_names()
        try:
            net, out_names = load_net(names)
        except Exception as exc:
            state.update(done=True, error="model load failed: %s" % exc)
            log.error("model load failed: %s", exc)
            cap.release()
            writer.release()
            return

        start = time.time()
        frame_index = 0
        suspect_frames = 0
        first_suspect = None
        alarm = False
        event_path = None
        while not self.stop_requested:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            seconds = frame_index / fps
            detections = detect(net, out_names, names, frame)
            suspect = select_suspect(detections, width, height)
            annotated = frame.copy()
            draw_context(annotated, detections, suspect)
            if suspect is not None:
                person, bike = suspect
                draw_suspect(annotated, person, bike)
                draw_alarm_banner(annotated)
                suspect_frames += 1
                if first_suspect is None:
                    first_suspect = fmt_time(seconds)
                    event_name = "suspect_%s.jpg" % datetime.now().strftime("%Y%m%d_%H%M%S")
                    event_path = os.path.join(EVENT_DIR, event_name)
                    cv2.imwrite(event_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    log.warning("SUSPECT DETECTED at %s score=%.3f box=%s",
                                first_suspect, person["score"], person["box"])
                    threading.Thread(target=beep, daemon=True).start()
                    alarm = True
            draw_time(annotated, seconds, suspect is not None)
            writer.write(annotated)

            ok_jpg, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok_jpg:
                state.update(latest_jpeg=jpg.tobytes())

            frame_index += 1
            elapsed = time.time() - start
            percent = (frame_index / float(total) * 100.0) if total else 0.0
            dets_out = []
            if suspect is not None:
                dets_out.append({"label": "SUSPECT", "score": round(suspect[0]["score"], 2)})
            dets_out.extend({"label": d["label"], "score": d["score"]} for d in detections[:8])
            state.update(
                frame=frame_index, percent=percent, elapsed=elapsed,
                fps_proc=frame_index / elapsed if elapsed > 0 else 0.0,
                suspect_active=suspect is not None, alarm=alarm,
                score=suspect[0]["score"] if suspect else 0.0,
                first_suspect=first_suspect, suspect_frames=suspect_frames,
                detections=dets_out, event_path=event_path,
            )

        cap.release()
        writer.release()
        state.update(percent=100.0)
        output = mux_audio()
        state.update(done=True, output_path=output, latest_jpeg=state.latest_jpeg)
        log.info("done: %s (%s frames, suspect frames %d)", output, frame_index, suspect_frames)


class Handler(BaseHTTPRequestHandler):
    server_version = "VideoDashboard/1.0"

    def log_message(self, fmt, *args):
        return

    def send_bytes(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self.send_bytes(HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/status":
            self.send_bytes(json.dumps(state.snapshot()).encode("utf-8"),
                            "application/json; charset=utf-8")
            return
        if path == "/stream.mjpg":
            self.stream_mjpeg()
            return
        if path == "/output.mp4":
            self.serve_video()
            return
        if path == "/event.jpg":
            with state.lock:
                event_path = state.event_path
            if event_path and os.path.isfile(event_path):
                with open(event_path, "rb") as handle:
                    self.send_bytes(handle.read(), "image/jpeg")
                return
            self.send_bytes(b"not found", "text/plain", 404)
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        self.send_bytes(b"not found", "text/plain", 404)

    def stream_mjpeg(self):
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with state.lock:
                    jpg = state.latest_jpeg
                if jpg:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(("Content-Length: %d\r\n\r\n" % len(jpg)).encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                time.sleep(0.09)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def serve_video(self):
        with state.lock:
            output_path = state.output_path
        if not output_path or not os.path.isfile(output_path):
            self.send_bytes(b"output not ready", "text/plain", 404)
            return
        size = os.path.getsize(output_path)
        start = 0
        end = size - 1
        status = 200
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            try:
                spec = range_header.split("=", 1)[1].split(",", 1)[0]
                first, last = spec.split("-", 1)
                if first:
                    start = int(first)
                if last:
                    end = min(int(last), size - 1)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", "bytes */%d" % size)
                    self.end_headers()
                    return
                status = 206
            except Exception:
                start, end, status = 0, size - 1, 200
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.end_headers()
        with open(output_path, "rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dashcam Video Analysis - Suspect Detection</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; font-family: Segoe UI, Arial, sans-serif; background: #0b0f14; color: #e6edf3; }
header { padding: 18px 24px 12px; border-bottom: 1px solid #1f2a36; background: #0f1620; }
h1 { margin: 0; font-size: 20px; letter-spacing: .2px; }
.sub { margin-top: 4px; color: #8b9bb0; font-size: 13px; }
.wrap { max-width: 1180px; margin: 0 auto; padding: 18px 24px 40px; }
.alarm { position: sticky; top: 0; z-index: 20; margin: 0 0 16px; padding: 14px 18px; border-radius: 8px;
  background: #b00020; color: #fff; font-weight: 800; font-size: 18px; letter-spacing: .6px;
  box-shadow: 0 6px 22px rgba(176,0,32,.38); animation: flash 1s infinite alternate; }
.alarm .meta { display: block; margin-top: 3px; font-size: 12px; font-weight: 500; opacity: .9; letter-spacing: 0; }
.hidden { display: none; }
@keyframes flash { from { filter: brightness(.84); } to { filter: brightness(1.16); } }
.card { background: #111a24; border: 1px solid #1f2e3d; border-radius: 10px; overflow: hidden; }
.media { background: #05080b; display: flex; justify-content: center; align-items: center; min-height: 280px; }
.media img, .media video { display: block; width: 100%; height: auto; max-height: 70vh; object-fit: contain; background: #05080b; }
.pad { padding: 16px 18px; }
.row { display: flex; gap: 16px; flex-wrap: wrap; align-items: center; justify-content: space-between; }
.status { font-weight: 700; }
.detail { margin-top: 6px; color: #8b9bb0; font-size: 13px; }
.bar { height: 9px; border-radius: 99px; background: #1b2836; overflow: hidden; margin-top: 12px; }
.bar > div { height: 100%; width: 0%; background: linear-gradient(90deg, #2f81f7, #35d07f); transition: width .25s ease; }
.summary { margin-top: 12px; color: #cdd9e5; font-size: 13px; line-height: 1.5; }
.summary b { color: #fff; }
.download { display: none; margin-top: 12px; padding: 9px 14px; border-radius: 6px; background: #1f6feb; color: #fff;
  text-decoration: none; font-weight: 700; font-size: 13px; }
.download:hover { background: #388bfd; }
.pill { display: inline-block; padding: 3px 8px; border-radius: 99px; background: #1b2836; color: #9fb3c8; font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>Dashcam Video Analysis</h1>
  <div class="sub">Model: YOLOv4 · target: person on two-wheeler · alarm: SUSPECT DETECTED</div>
</header>
<div class="wrap">
  <div id="alarm" class="alarm hidden">SUSPECT DETECTED<span id="alarmMeta" class="meta"></span></div>
  <div class="card">
    <div class="media">
      <img id="live" src="/stream.mjpg" alt="live annotated analysis">
      <video id="playback" controls loop playsinline preload="metadata" style="display:none"></video>
    </div>
    <div class="pad">
      <div class="row">
        <div>
          <div id="status" class="status">Starting analysis…</div>
          <div id="detail" class="detail"></div>
        </div>
        <div id="pill" class="pill">processing</div>
      </div>
      <div class="bar"><div id="progress"></div></div>
      <div id="summary" class="summary">Reading the uploaded video and running the suspect model.</div>
      <a id="download" class="download" href="/output.mp4" download>Download annotated video</a>
    </div>
  </div>
</div>
<script>
let alarmShown = false;
let videoSet = false;
function beep() {
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    const ctx = new Ctx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "square";
    osc.frequency.value = 920;
    gain.gain.value = 0.06;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.55);
  } catch (e) {}
}
async function tick() {
  try {
    const res = await fetch("/status", { cache: "no-store" });
    const s = await res.json();
    document.getElementById("progress").style.width = (s.percent || 0) + "%";
    document.getElementById("status").textContent = s.done ? "Analysis complete" : "Analyzing video…";
    document.getElementById("detail").textContent =
      s.model + " · " + (s.fps_proc || 0).toFixed(1) + " fps processing · frame " +
      (s.frame || 0) + "/" + (s.total || 0) + " · suspect frames " + (s.suspect_frames || 0);
    document.getElementById("pill").textContent = s.done ? "complete" : "processing";
    if (s.error) {
      document.getElementById("summary").innerHTML = "<b>Error:</b> " + s.error;
    }
    if (s.alarm) {
      const el = document.getElementById("alarm");
      el.classList.remove("hidden");
        document.getElementById("alarmMeta").textContent =
        (s.first_suspect ? "First match at " + s.first_suspect + " · " : "") +
        "suspect score " + (s.score || 0).toFixed(2);
      if (!alarmShown) {
        alarmShown = true;
        beep();
      }
    }
    if (s.done && !videoSet) {
      videoSet = true;
      document.getElementById("live").style.display = "none";
      const video = document.getElementById("playback");
      video.style.display = "block";
      video.src = "/output.mp4";
      video.play().catch(() => {});
      document.getElementById("download").style.display = "inline-block";
      const text = s.suspect_frames
        ? "<b>SUSPECT DETECTED</b> in " + s.suspect_frames + " frames" +
          (s.first_suspect ? ", first at " + s.first_suspect : "") + "."
        : "No suspect was detected in this video.";
      document.getElementById("summary").innerHTML = text +
        (s.output_ready ? "<br>Annotated video saved and ready to download." : "");
    }
  } catch (e) {}
  setTimeout(tick, 500);
}
tick();
</script>
</body>
</html>
"""


def main():
    logging.basicConfig(level=logging.INFO)
    for path in (OUTPUT_PATH, SILENT_PATH):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    log.info("starting video dashboard on http://127.0.0.1:%d/", PORT)
    processor = Processor()
    processor.start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        processor.stop_requested = True
        server.shutdown()


if __name__ == "__main__":
    main()
