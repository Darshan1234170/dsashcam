#!/usr/bin/env python3
"""Local object detection for the DH_M6 dashcam relay stream.

Runs YOLOv4-tiny (COCO) through OpenCV DNN on the local relay feed,
publishes an annotated JPEG for the dashboard and saves event snapshots.
No cloud services and no PyTorch dependency.
"""

import datetime
import glob
import os
import threading
import time

import cv2
import numpy as np

try:
    import suspect_face
    FACE_IMPORT_ERROR = None
except Exception as exc:
    suspect_face = None
    FACE_IMPORT_ERROR = str(exc)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
EVENT_DIR = os.path.join(BASE_DIR, "vision_events")
CFG_FILE = os.path.join(MODEL_DIR, "yolov4-tiny.cfg")
WEIGHTS_FILE = os.path.join(MODEL_DIR, "yolov4-tiny.weights")
NAMES_FILE = os.path.join(MODEL_DIR, "coco.names")

MODELS = {
    "fast": {
        "label": "Fast · YOLOv4-tiny 416",
        "cfg": os.path.join(MODEL_DIR, "yolov4-tiny.cfg"),
        "weights": os.path.join(MODEL_DIR, "yolov4-tiny.weights"),
        "size": 416,
    },
    "accurate": {
        "label": "Accurate · YOLOv4 512",
        "cfg": os.path.join(MODEL_DIR, "yolov4.cfg"),
        "weights": os.path.join(MODEL_DIR, "yolov4.weights"),
        "size": 512,
    },
}
DEFAULT_MODEL = "fast"
TARGET_LABELS = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
CONF_THRESHOLD = 0.40
NMS_THRESHOLD = 0.40
EVENT_MIN_SCORE = 0.50
EVENT_COOLDOWN = 8.0
MAX_EVENTS = 300
PROCESS_INTERVAL = 0.15
JPEG_QUALITY = 80
SUSPECT_ALERT_COOLDOWN = 12.0
SUSPECT_VISIBLE_SECONDS = 3.0

os.makedirs(EVENT_DIR, exist_ok=True)
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


def list_events():
    files = glob.glob(os.path.join(EVENT_DIR, "*.jpg"))
    files.sort(key=os.path.getmtime, reverse=True)
    out = []
    for path in files:
        name = os.path.basename(path)
        label = os.path.splitext(name)[0].rsplit("_", 1)[-1]
        try:
            stat = os.stat(path)
        except OSError:
            continue
        out.append({
            "name": name,
            "label": label,
            "size": stat.st_size,
            "date": datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        })
    return out


def count_events():
    return len(glob.glob(os.path.join(EVENT_DIR, "*.jpg")))


def model_options():
    out = []
    for key, info in MODELS.items():
        out.append({
            "key": key,
            "label": info["label"],
            "available": all(os.path.isfile(path)
                             for path in (info["cfg"], info["weights"], NAMES_FILE)),
        })
    return out


class VisionWorker:
    def __init__(self, url, log, model=DEFAULT_MODEL):
        if model not in MODELS:
            model = DEFAULT_MODEL
        self.model = model
        self.model_info = MODELS[model]
        self.url = url
        self.log = log
        self._lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()
        self._latest = None
        self._detections = []
        self._infer_ms = 0.0
        self._fps = 0.0
        self._last_error = None
        self._last_processed = 0.0
        self._last_events = {}
        self._frame_size = [0, 0]
        self._face = None
        self._face_error = None
        self._face_ms = 0.0
        self._faces_now = 0
        self._suspect_last = 0.0
        self._suspect_score = 0.0
        self._suspect_alarm_last = 0.0
        self._load_face()

    def _load_face(self):
        if suspect_face is None:
            self._face_error = FACE_IMPORT_ERROR or "face module unavailable"
            return
        try:
            self._face = suspect_face.FaceEngine(self.log)
            self._face_error = None
        except Exception as exc:
            self._face = None
            self._face_error = "face engine: %s" % exc
            self.log.warning("suspect: %s", self._face_error)

    def files_ready(self):
        info = self.model_info
        return all(os.path.isfile(path) for path in (info["cfg"], info["weights"], NAMES_FILE))

    def running(self):
        thread = self._thread
        return thread is not None and thread.is_alive()

    def latest_jpeg(self):
        return self._latest

    def start(self):
        with self._lock:
            if self.running():
                return True, "already running"
            if not self.files_ready():
                return False, "model files missing in models/ (yolov4-tiny.cfg, .weights, coco.names)"
            if self._face is None:
                self._load_face()
            self._stop = threading.Event()
            self._last_error = None
            self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True)
            self._thread.start()
        self.log.info("vision started on %s", self.url)
        return True, "started"

    def stop(self):
        with self._lock:
            thread = self._thread
            self._thread = None
            self._stop.set()
        if thread is not None:
            thread.join(timeout=6)
        self._latest = None
        self._detections = []
        self._fps = 0.0
        self._faces_now = 0
        self._suspect_last = 0.0
        self._suspect_score = 0.0
        self._face_ms = 0.0
        self.log.info("vision stopped")
        return True, "stopped"

    def status(self):
        if suspect_face is not None:
            info = suspect_face.enrollment_info()
        else:
            info = {"enrolled": False, "photos": 0,
                    "threshold": 0.0, "error": FACE_IMPORT_ERROR}
        visible = (self._suspect_last > 0 and
                   (time.time() - self._suspect_last) < SUSPECT_VISIBLE_SECONDS)
        return {
            "running": self.running(),
            "model": self.model_info["label"],
            "model_key": self.model,
            "input_size": self.model_info["size"],
            "fps": round(self._fps, 1),
            "infer_ms": round(self._infer_ms, 1),
            "frame": list(self._frame_size),
            "detections": list(self._detections),
            "error": self._last_error,
            "event_count": count_events(),
            "suspect_enrolled": bool(info.get("enrolled")),
            "suspect_photos": int(info.get("photos") or 0),
            "suspect_threshold": round(float(info.get("threshold") or 0.0), 2),
            "suspect_detected": visible,
            "suspect_score": round(self._suspect_score, 3) if visible else 0.0,
            "suspect_last": (datetime.datetime.fromtimestamp(self._suspect_last)
                             .strftime("%Y-%m-%d %H:%M:%S")) if self._suspect_last else None,
            "suspect_error": self._face_error or info.get("error"),
            "face_ms": round(self._face_ms, 1),
            "faces": self._faces_now,
        }

    def _run(self, stop):
        info = self.model_info
        size = info["size"]
        try:
            names = [line.strip() for line in open(NAMES_FILE, encoding="utf-8")
                     if line.strip()]
            net = cv2.dnn.readNetFromDarknet(info["cfg"], info["weights"])
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            layer_names = net.getLayerNames()
            out_names = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
            net.setInput(cv2.dnn.blobFromImage(
                np.zeros((size, size, 3), dtype=np.uint8), 1 / 255.0, (size, size),
                swapRB=True, crop=False))
            net.forward(out_names)
        except Exception as exc:
            self._last_error = "model load failed: %s" % exc
            self.log.error("vision: %s", self._last_error)
            return

        params = []
        open_ms = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
        read_ms = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
        if open_ms is not None:
            params += [open_ms, 15000]
        if read_ms is not None:
            params += [read_ms, 15000]

        cap = None
        while not stop.is_set():
            try:
                if cap is None:
                    cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    if not cap.isOpened():
                        cap.release()
                        cap = None
                        self._last_error = "cannot open relay stream"
                        stop.wait(3.0)
                        continue
                    self._last_error = None

                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    cap = None
                    self._last_error = "stream lost"
                    stop.wait(2.0)
                    continue

                now = time.time()
                if now - self._last_processed < PROCESS_INTERVAL:
                    continue
                dt = now - self._last_processed if self._last_processed else 0.0
                self._last_processed = now

                height, width = frame.shape[:2]
                blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (size, size),
                                             swapRB=True, crop=False)
                net.setInput(blob)
                started = time.perf_counter()
                outputs = net.forward(out_names)
                infer_ms = (time.perf_counter() - started) * 1000.0
                detections = self._parse(outputs, names, width, height)

                face_results = []
                face_ms = 0.0
                best_suspect = None
                if self._face is not None:
                    try:
                        face_started = time.perf_counter()
                        face_results = self._face.estimate(frame)
                        face_ms = (time.perf_counter() - face_started) * 1000.0
                    except Exception as exc:
                        self._face_error = "face error: %s" % exc
                        self.log.warning("suspect: %s", self._face_error)
                self._face_ms = face_ms
                self._faces_now = len(face_results)
                if face_results:
                    best_suspect = next((f for f in face_results if f["suspect"]), None)
                if best_suspect is not None:
                    self._suspect_last = now
                    self._suspect_score = float(best_suspect["suspect_score"])

                for det in detections:
                    det["suspect"] = False
                if best_suspect is not None:
                    fx, fy, fw, fh = best_suspect["box"]
                    fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
                    for det in detections:
                        if det["label"] != "person":
                            continue
                        dx, dy, dw, dh = det["box"]
                        if dx <= fcx <= dx + dw and dy <= fcy <= dy + dh:
                            det["suspect"] = True

                annotated = frame.copy()
                for det in detections:
                    x, y, bw, bh = det["box"]
                    if det["suspect"]:
                        color = (0, 0, 235)
                    else:
                        color = (0, 210, 90) if det["label"] == "person" else (60, 170, 255)
                    thickness = 3 if det["suspect"] else 2
                    cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, thickness)
                    text = ("SUSPECT person %.2f" % det["score"]) if det["suspect"] \
                        else ("%s %.2f" % (det["label"], det["score"]))
                    cv2.putText(annotated, text, (x, max(14, y - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

                if best_suspect is not None:
                    fx, fy, fw, fh = best_suspect["box"]
                    pad = max(2, int(min(fw, fh) * 0.06))
                    fx0, fy0 = max(0, fx - pad), max(0, fy - pad)
                    fx1 = min(width - 1, fx + fw + pad)
                    fy1 = min(height - 1, fy + fh + pad)
                    cv2.rectangle(annotated, (fx0, fy0), (fx1, fy1), (0, 0, 255), 3)
                    label = "SUSPECT %.2f" % best_suspect["suspect_score"]
                    (tw, th), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    ty = max(0, fy0 - th - 10)
                    cv2.rectangle(annotated, (fx0, ty),
                                  (min(width - 1, fx0 + tw + 12), ty + th + 10),
                                  (0, 0, 220), -1)
                    cv2.putText(annotated, label, (fx0 + 6, ty + th + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255),
                                2, cv2.LINE_AA)

                ok, jpg = cv2.imencode(".jpg", annotated,
                                       [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if not ok:
                    continue

                if dt > 0:
                    instant = 1.0 / dt
                    self._fps = instant if not self._fps else 0.85 * self._fps + 0.15 * instant

                self._latest = jpg.tobytes()
                dets_out = [{"label": d["label"], "score": d["score"]}
                            for d in detections[:8]]
                if best_suspect is not None:
                    dets_out.insert(0, {
                        "label": "SUSPECT",
                        "score": round(best_suspect["suspect_score"], 2),
                    })
                self._detections = dets_out[:8]
                self._infer_ms = infer_ms + face_ms
                self._frame_size = [width, height]
                self._maybe_event(annotated, detections, now)
                self._maybe_suspect(frame, annotated, best_suspect, now)
            except Exception as exc:
                self._last_error = "worker error: %s" % exc
                self.log.warning("vision: %s", self._last_error)
                stop.wait(2.0)

        if cap is not None:
            cap.release()
        if self._thread is threading.current_thread():
            self._latest = None
            self._detections = []

    def _parse(self, outputs, names, width, height):
        boxes = []
        scores = []
        class_ids = []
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
                cx, cy, bw, bh = row[0] * width, row[1] * height, row[2] * width, row[3] * height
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
                    "score": round(float(scores[idx]), 2),
                    "box": boxes[idx],
                })
        detections.sort(key=lambda det: -det["score"])
        return detections

    def _maybe_event(self, frame, detections, now):
        for det in detections:
            if det["score"] < EVENT_MIN_SCORE:
                continue
            label = det["label"]
            if now - self._last_events.get(label, 0.0) < EVENT_COOLDOWN:
                continue
            self._last_events[label] = now
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            name = "%s_%s.jpg" % (stamp, label)
            path = os.path.join(EVENT_DIR, name)
            try:
                cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self.log.info("vision event: %s", name)
            except Exception as exc:
                self.log.warning("vision event save failed: %s", exc)
            self._cleanup_events()
            break

    def _maybe_suspect(self, frame, annotated, best, now):
        if best is None:
            return
        if now - self._suspect_alarm_last < SUSPECT_ALERT_COOLDOWN:
            return
        self._suspect_alarm_last = now
        score = float(best["suspect_score"])
        self.log.warning("SUSPECT DETECTED score=%.3f box=%s",
                         score, best["box"])
        try:
            suspect_face.save_hit(frame, best, score, annotated=annotated)
        except Exception as exc:
            self.log.warning("suspect hit save failed: %s", exc)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        name = "%s_suspect.jpg" % stamp
        try:
            cv2.imwrite(os.path.join(EVENT_DIR, name), annotated,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            self._cleanup_events()
        except Exception as exc:
            self.log.warning("suspect event save failed: %s", exc)
        threading.Thread(target=self._alarm_beep, daemon=True).start()

    def _alarm_beep(self):
        try:
            import winsound
            for _ in range(2):
                winsound.Beep(1600, 220)
                time.sleep(0.10)
                winsound.Beep(950, 320)
                time.sleep(0.10)
        except Exception:
            pass

    def _cleanup_events(self):
        files = glob.glob(os.path.join(EVENT_DIR, "*.jpg"))
        if len(files) <= MAX_EVENTS:
            return
        files.sort(key=os.path.getmtime)
        for path in files[:len(files) - MAX_EVENTS]:
            try:
                os.remove(path)
            except OSError:
                pass
