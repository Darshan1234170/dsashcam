#!/usr/bin/env python3
"""Suspect face enrollment and recognition for the DH_M6 dashboard.

Uses OpenCV's YuNet face detector and SFace recognizer (ONNX, CPU).
Enrollment stores normalized embeddings for one identity; runtime matches
faces against them and reports a SUSPECT score.
"""

import datetime
import json
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "face")
YUNET_FILE = os.path.join(MODEL_DIR, "yunet.onnx")
SFACE_FILE = os.path.join(MODEL_DIR, "sface.onnx")

SUSPECT_DIR = os.path.join(BASE_DIR, "suspect")
PHOTO_DIR = os.path.join(SUSPECT_DIR, "photos")
FACE_DIR = os.path.join(SUSPECT_DIR, "faces")
HITS_DIR = os.path.join(SUSPECT_DIR, "hits")
DB_FILE = os.path.join(SUSPECT_DIR, "db.npz")
META_FILE = os.path.join(SUSPECT_DIR, "db.json")

DEFAULT_THRESHOLD = float(os.environ.get("SUSPECT_THRESHOLD", "0.42"))
DETECT_SCORE = 0.60
MIN_FACE_PX = 48
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}

FFMPEG_FALLBACK = (
    r"C:\Users\ACER\AppData\Local\Microsoft\WinGet\Packages"
    r"\yt-dlp.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\ffmpeg-N-121583-g4348bde2d2-win64-gpl\bin\ffmpeg.exe"
)


def _ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    return FFMPEG_FALLBACK if os.path.isfile(FFMPEG_FALLBACK) else None


def load_bgr(path):
    """Load an image (including HEIC via ffmpeg) as a BGR numpy array."""
    ext = os.path.splitext(path)[1].lower()
    tmp_path = None
    try:
        if ext in (".heic", ".heif"):
            ff = _ffmpeg()
            if not ff:
                raise RuntimeError("HEIC photo needs ffmpeg on PATH")
            fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
            os.close(fd)
            subprocess.run(
                [ff, "-hide_banner", "-loglevel", "error", "-y", "-i", path,
                 "-update", "1", tmp_path],
                check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            source = tmp_path
        else:
            source = path
        from PIL import Image, ImageOps
        image = Image.open(source)
        image = ImageOps.exif_transpose(image).convert("RGB")
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def enrollment_info():
    """Cheap status read used by the dashboard before models are loaded."""
    info = {
        "enrolled": False,
        "photos": 0,
        "threshold": DEFAULT_THRESHOLD,
        "enrolled_at": None,
        "error": None,
    }
    if not os.path.isfile(DB_FILE):
        return info
    try:
        with np.load(DB_FILE) as data:
            info["photos"] = int(len(data["embeddings"]))
        if os.path.isfile(META_FILE):
            with open(META_FILE, encoding="utf-8") as fh:
                meta = json.load(fh)
            info["threshold"] = float(meta.get("threshold", DEFAULT_THRESHOLD))
            info["enrolled_at"] = meta.get("enrolled_at")
        info["enrolled"] = info["photos"] > 0
    except Exception as exc:
        info["error"] = str(exc)
    return info


class FaceEngine:
    def __init__(self, log=None, load_db=True, threshold=None):
        self.log = log or (lambda *args: None)
        self.threshold = float(threshold or DEFAULT_THRESHOLD)
        self.detector = None
        self.recognizer = None
        self.embeddings = None
        self.mean = None
        self.names = []
        self.enrolled = False
        self.error = None
        self._load_models()
        if load_db:
            self.load_db()

    def _info(self, message, *args):
        try:
            if hasattr(self.log, "info"):
                self.log.info(message, *args)
            else:
                self.log(message % args if args else message)
        except Exception:
            pass

    def _warn(self, message, *args):
        try:
            if hasattr(self.log, "warning"):
                self.log.warning(message, *args)
            else:
                self.log(message % args if args else message)
        except Exception:
            pass

    def _load_models(self):
        if not os.path.isfile(YUNET_FILE) or not os.path.isfile(SFACE_FILE):
            raise RuntimeError("face models missing in models/face")
        self.detector = cv2.FaceDetectorYN.create(
            YUNET_FILE, "", (320, 320), DETECT_SCORE, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(SFACE_FILE, "")

    def load_db(self):
        if not os.path.isfile(DB_FILE):
            return False
        with np.load(DB_FILE) as data:
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            self.mean = np.asarray(data["mean"], dtype=np.float32).reshape(-1)
            self.names = [str(n) for n in data["names"]]
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
        self.embeddings = embeddings / norms
        mean_norm = np.linalg.norm(self.mean) + 1e-9
        self.mean = self.mean / mean_norm
        self.enrolled = len(self.embeddings) > 0
        if os.path.isfile(META_FILE):
            try:
                with open(META_FILE, encoding="utf-8") as fh:
                    meta = json.load(fh)
                self.threshold = float(meta.get("threshold", self.threshold))
            except Exception:
                pass
        self._info("suspect: loaded %d enrolled face(s), threshold %.2f",
                   len(self.embeddings), self.threshold)
        return True

    def detect(self, frame):
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        ok, faces = self.detector.detect(frame)
        if not ok or faces is None:
            return []
        results = []
        for row in faces:
            x, y, bw, bh = [int(v) for v in row[:4]]
            x = max(0, min(x, width - 2))
            y = max(0, min(y, height - 2))
            bw = max(2, min(bw, width - x))
            bh = max(2, min(bh, height - y))
            results.append({
                "box": [x, y, bw, bh],
                "score": float(row[-1]),
                "row": row,
            })
        return results

    def embed(self, frame, face_row):
        aligned = self.recognizer.alignCrop(frame, face_row)
        feature = np.asarray(self.recognizer.feature(aligned), dtype=np.float32)
        feature = feature.reshape(-1)
        feature /= (np.linalg.norm(feature) + 1e-9)
        return feature, aligned

    def estimate(self, frame):
        out = []
        for face in self.detect(frame):
            x, y, bw, bh = face["box"]
            if min(bw, bh) < MIN_FACE_PX:
                continue
            try:
                feature, aligned = self.embed(frame, face["row"])
            except Exception as exc:
                self._warn("suspect: face embed failed: %s", exc)
                continue
            score = 0.0
            if self.enrolled:
                score = float(np.max(self.embeddings @ feature))
                if self.mean is not None:
                    score = max(score, float(np.dot(self.mean, feature)))
            out.append({
                "box": face["box"],
                "face_score": face["score"],
                "suspect_score": score,
                "suspect": bool(self.enrolled and score >= self.threshold),
                "aligned": aligned,
            })
        out.sort(key=lambda f: f["suspect_score"], reverse=True)
        return out


def enroll_from_folder(folder, threshold=None, log=print):
    """Enroll all usable faces in folder into suspect/db.npz."""
    os.makedirs(FACE_DIR, exist_ok=True)
    os.makedirs(HITS_DIR, exist_ok=True)
    if not os.path.isdir(folder):
        raise RuntimeError("photo folder not found: %s" % folder)

    paths = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in IMAGE_EXTS:
            paths.append(path)
    if not paths:
        raise RuntimeError("no image files in %s" % folder)

    engine = FaceEngine(log=log, load_db=False, threshold=threshold)
    limit = float(threshold or DEFAULT_THRESHOLD)
    features = []
    names = []
    records = []
    aligned_faces = []

    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            frame = load_bgr(path)
        except Exception as exc:
            log("SKIP %s: cannot read (%s)" % (name, exc))
            continue
        faces = engine.detect(frame)
        if not faces:
            log("SKIP %s: no face detected" % name)
            continue
        face = max(faces, key=lambda f: f["box"][2] * f["box"][3])
        x, y, bw, bh = face["box"]
        if min(bw, bh) < MIN_FACE_PX:
            log("SKIP %s: face too small (%dx%d)" % (name, bw, bh))
            continue
        try:
            feature, aligned = engine.embed(frame, face["row"])
        except Exception as exc:
            log("SKIP %s: embed failed (%s)" % (name, exc))
            continue
        features.append(feature)
        names.append(name)
        aligned_faces.append((name, aligned))
        cv2.imwrite(os.path.join(FACE_DIR, name + ".jpg"), aligned,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        records.append({
            "photo": os.path.basename(path),
            "face_box": [x, y, bw, bh],
            "face_score": round(face["score"], 3),
        })
        log("OK %s: face %dx%d, detector %.2f" % (name, bw, bh, face["score"]))

    if not features:
        raise RuntimeError("no usable faces found in %s" % folder)

    embeddings = np.vstack(features).astype(np.float32)
    embeddings /= (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)
    mean = embeddings.mean(axis=0)
    mean /= (np.linalg.norm(mean) + 1e-9)

    np.savez_compressed(DB_FILE, embeddings=embeddings, mean=mean,
                        names=np.asarray(names))
    meta = {
        "identity": "suspect",
        "enrolled_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_folder": folder,
        "threshold": limit,
        "detector": "YuNet 2023mar",
        "recognizer": "SFace 2021dec",
        "photos": records,
    }
    with open(META_FILE, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    # Pairwise same-identity scores (for calibration/diagnostics).
    sims = embeddings @ embeddings.T
    pair_scores = []
    for i in range(len(embeddings)):
        others = np.delete(sims[i], i)
        if len(others):
            pair_scores.append(float(others.max()))
    log("enrolled %d face(s); pairwise max similarity: min %.3f, avg %.3f"
        % (len(embeddings), min(pair_scores or [0]), float(np.mean(pair_scores or [0]))))

    try:
        from PIL import Image, ImageDraw, ImageFont
        cell = 220
        cols = min(4, len(aligned_faces))
        rows = (len(aligned_faces) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, rows * (cell + 24)), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except Exception:
            font = ImageFont.load_default()
        for i, (name, aligned) in enumerate(aligned_faces):
            rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb).resize((cell, cell), Image.LANCZOS)
            x = (i % cols) * cell
            y = (i // cols) * (cell + 24)
            sheet.paste(img, (x, y))
            draw.text((x + 4, y + cell + 3), name, fill=(255, 255, 255), font=font)
        sheet.save(os.path.join(SUSPECT_DIR, "enrolled_faces.jpg"), "JPEG", quality=90)
    except Exception as exc:
        log("contact sheet failed: %s" % exc)

    return {
        "photos": len(embeddings),
        "threshold": limit,
        "pair_min": min(pair_scores or [0]),
        "pair_avg": float(np.mean(pair_scores or [0])),
        "db": DB_FILE,
    }


def save_hit(frame, face, score, annotated=None):
    """Save an annotated frame and the matched face crop; return paths."""
    os.makedirs(HITS_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    frame_path = os.path.join(HITS_DIR, "%s_suspect.jpg" % stamp)
    cv2.imwrite(frame_path, annotated if annotated is not None else frame,
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    x, y, bw, bh = face["box"]
    pad_x = int(bw * 0.25)
    pad_y = int(bh * 0.35)
    height, width = frame.shape[:2]
    crop = frame[max(0, y - pad_y):min(height, y + bh + pad_y),
                 max(0, x - pad_x):min(width, x + bw + pad_x)]
    crop_path = os.path.join(HITS_DIR, "%s_face.jpg" % stamp)
    if crop.size:
        cv2.imwrite(crop_path, cv2.resize(crop, (224, 224)), [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(SUSPECT_DIR, "alerts.log"), "a", encoding="utf-8") as fh:
        fh.write("%s SUSPECT score=%.3f box=%s\n"
                 % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    score, face["box"]))
    return frame_path, crop_path
