#!/usr/bin/env python3
"""Local dashboard for the DH_M6 dashcam RTSP feed.

Serves a browser dashboard with live video (MJPEG), snapshots,
and MP4 recording. Requires only Python 3 and ffmpeg.
"""

import datetime
import glob
import json
import logging
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from urllib.parse import unquote, urlparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REC_DIR = os.path.join(BASE_DIR, "recordings")
PID_FILE = os.path.join(BASE_DIR, "server.pid")
os.makedirs(REC_DIR, exist_ok=True)

CAM_IP = os.environ.get("DASHCAM_IP", "192.168.1.1")
CAM_RTSP = os.environ.get("DASHCAM_RTSP", "rtsp://%s/liveRTSP/av4" % CAM_IP)
DEFAULT_PORT = int(os.environ.get("DASHCAM_PORT", "8095"))
NO_BROWSER = os.environ.get("DASHCAM_NO_BROWSER") == "1"

MEDIAMTX_DIR = os.path.join(BASE_DIR, "mediamtx")
MEDIAMTX_EXE = os.path.join(MEDIAMTX_DIR, "mediamtx.exe")
MEDIAMTX_CFG = os.path.join(MEDIAMTX_DIR, "dashcam.yml")
RELAY_PORT_BASE = 18554
RELAY_PORT = RELAY_PORT_BASE
RELAY_URL = "rtsp://127.0.0.1:%d/cam" % RELAY_PORT
RELAY_URL_FILE = os.path.join(BASE_DIR, "relay_url.txt")

REC_RETENTION_DAYS = 7
REC_MAX_BYTES = 50 * 1024 ** 3

SETTINGS_FILE = os.path.join(BASE_DIR, "settings.json")

try:
    import vision as vision_mod
    VISION_IMPORT_ERROR = None
except Exception as exc:
    vision_mod = None
    VISION_IMPORT_ERROR = str(exc)

VISION = None


def load_settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(settings):
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as fh:
            json.dump(settings, fh, indent=2)
    except OSError as exc:
        logger.warning("could not save settings: %s", exc)


def set_vision_enabled(enabled):
    settings = load_settings()
    settings["vision_enabled"] = bool(enabled)
    save_settings(settings)


STREAM_URL = CAM_RTSP
MEDIAMTX_PROC = None
MEDIAMTX_LOG = None


def setup_logging():
    log = logging.getLogger("dh_m6")
    log.setLevel(logging.INFO)
    log.handlers[:] = []
    file_handler = RotatingFileHandler(
        os.path.join(BASE_DIR, "dashboard.log"),
        maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    log.addHandler(file_handler)
    if sys.stderr is not None:
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(console)
    return log


logger = setup_logging()


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    local = os.environ.get("LOCALAPPDATA", "")
    pattern = os.path.join(local, "Microsoft", "WinGet", "Packages",
                           "yt-dlp.FFmpeg*", "**", "bin", "ffmpeg.exe")
    hits = glob.glob(pattern, recursive=True)
    if hits:
        return hits[0]
    return "ffmpeg"


FFMPEG = find_ffmpeg()
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class FrameBroker:
    """Single upstream RTSP connection, fanned out to browser clients."""

    def __init__(self, url):
        self.url = url
        self.latest = None
        self.last_ts = 0.0
        self._subs = []
        self._lock = threading.Lock()
        self._stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def subscribe(self):
        q = queue.Queue(maxsize=1)
        with self._lock:
            self._subs.append(q)
            latest = self.latest
        if latest:
            try:
                q.put_nowait(latest)
            except queue.Full:
                pass
        return q

    def unsubscribe(self, q):
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def alive(self):
        return self.latest is not None and (time.time() - self.last_ts) < 6

    def _publish(self, jpeg):
        with self._lock:
            self.latest = jpeg
            self.last_ts = time.time()
            subs = list(self._subs)
        for q in subs:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(jpeg)
            except queue.Full:
                pass

    def _run(self):
        cmd = [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-rtsp_transport", "tcp", "-timeout", "5000000",
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-i", self.url,
            "-an", "-vf", "fps=12", "-q:v", "6",
            "-f", "mpjpeg", "-boundary_tag", "frame", "pipe:1",
        ]
        while not self._stop:
            proc = None
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, bufsize=0,
                                        creationflags=CREATE_NO_WINDOW)
                buf = b""
                while not self._stop:
                    chunk = proc.stdout.read(65536)
                    if not chunk:
                        break
                    buf += chunk
                    if len(buf) > 8_000_000:
                        buf = b""
                    while True:
                        start = buf.find(b"\xff\xd8")
                        if start < 0:
                            buf = buf[-1:] if buf.endswith(b"\xff") else b""
                            break
                        end = buf.find(b"\xff\xd9", start + 2)
                        if end < 0:
                            if start > 0:
                                buf = buf[start:]
                            break
                        jpeg = buf[start:end + 2]
                        buf = buf[end + 2:]
                        if len(jpeg) > 2000:
                            self._publish(jpeg)
            except Exception:
                pass
            finally:
                if proc is not None:
                    try:
                        proc.kill()
                    except OSError:
                        pass
            had_frames = self.last_ts > 0
            self.last_ts = 0.0
            if not self._stop:
                time.sleep(2.0 if had_frames else 5.0)


def cleanup_recordings():
    files = []
    for path in glob.glob(os.path.join(REC_DIR, "*.mp4")):
        try:
            files.append((os.path.getmtime(path), path, os.path.getsize(path)))
        except OSError:
            continue
    files.sort()
    total = sum(item[2] for item in files)
    now = time.time()
    removed = 0
    for mtime, path, size in files:
        if total <= REC_MAX_BYTES and (now - mtime) <= REC_RETENTION_DAYS * 86400:
            continue
        try:
            os.remove(path)
            total -= size
            removed += 1
        except OSError:
            continue
    if removed:
        logger.info("retention: removed %d recording(s), %.1f GB kept",
                    removed, total / 1024 ** 3)
    return removed


class Recorder:
    SEGMENT_SECONDS = 300
    MIN_FREE_GB = 5

    def __init__(self):
        self._lock = threading.Lock()
        self._proc = None
        self._started = None
        self._session = False
        self._last_attempt = 0.0
        self._last_resume_log = 0.0

    def _spawn_locked(self):
        pattern = os.path.join(REC_DIR, "dashcam_%Y%m%d_%H%M%S.mp4")
        cmd = [
            FFMPEG, "-hide_banner", "-loglevel", "error",
            "-rtsp_transport", "tcp", "-timeout", "5000000",
            "-i", STREAM_URL,
            "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "96k",
            "-f", "segment", "-segment_time", str(self.SEGMENT_SECONDS),
            "-segment_format", "mp4",
            "-segment_format_options", "movflags=frag_keyframe+empty_moov+default_base_moof",
            "-reset_timestamps", "1", "-strftime", "1", "-y", pattern,
        ]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW)

    def status(self):
        with self._lock:
            active = self._proc is not None and self._proc.poll() is None
            if self._session and not active and (time.time() - self._last_attempt) > 10:
                self._last_attempt = time.time()
                try:
                    self._spawn_locked()
                    active = True
                    if time.time() - self._last_resume_log > 300:
                        self._last_resume_log = time.time()
                        logger.warning("recording interrupted; retrying in background")
                except OSError as exc:
                    logger.error("recording restart failed: %s", exc)
            elif self._proc is not None and not active:
                self._proc = None
            return {
                "recording": self._session,
                "file": "segments" if self._session else None,
                "elapsed": int(time.time() - self._started) if self._session and self._started else 0,
            }

    def start(self):
        with self._lock:
            if self._session:
                return False, "Already recording"
            free_gb = shutil.disk_usage(REC_DIR).free / 1024 ** 3
            if free_gb < self.MIN_FREE_GB:
                return False, "Low disk space: %.1f GB free" % free_gb
            cleanup_recordings()
            self._session = True
            self._started = time.time()
            self._last_attempt = time.time()
            try:
                self._spawn_locked()
            except OSError as exc:
                self._session = False
                self._started = None
                return False, "Could not start ffmpeg: %s" % exc
        time.sleep(1.5)
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None:
                self._session = False
                self._started = None
                self._proc = None
                return False, "Camera refused the recording stream (busy or offline)"
        logger.info("recording started")
        return True, "Recording started (5-minute segments)"

    def stop(self):
        with self._lock:
            self._session = False
            proc = self._proc
            self._proc = None
            self._started = None
        if proc is None or proc.poll() is not None:
            return False, "Not recording"
        try:
            proc.stdin.write(b"q")
            proc.stdin.flush()
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        logger.info("recording stopped")
        return True, "Recording stopped"

    def kill(self):
        with self._lock:
            self._session = False
            proc = self._proc
            self._proc = None
            self._started = None
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass


BROKER = None
RECORDER = Recorder()


def port_open(port):
    try:
        sock = socket.create_connection(("127.0.0.1", port), timeout=0.4)
        sock.close()
        return True
    except OSError:
        return False


def write_relay_config():
    cfg = (
        "logLevel: error\n"
        "logDestinations: [stdout]\n"
        "rtspAddress: 127.0.0.1:%d\n"
        "rtspTransports: [tcp]\n"
        "rtmp: false\nhls: false\nwebrtc: false\nsrt: false\nmoq: false\n"
        "api: false\nmetrics: false\npprof: false\nplayback: false\n"
        "paths:\n"
        "  cam:\n"
        "    source: %s\n"
        "    sourceOnDemand: false\n"
        "    rtspTransport: tcp\n"
    ) % (RELAY_PORT, CAM_RTSP)
    with open(MEDIAMTX_CFG, "w", encoding="utf-8") as fh:
        fh.write(cfg)


def spawn_relay():
    """Launch the MediaMTX process; safe to call again after a crash."""
    global MEDIAMTX_PROC, MEDIAMTX_LOG
    MEDIAMTX_LOG = open(os.path.join(MEDIAMTX_DIR, "dashcam-relay.log"), "ab")
    MEDIAMTX_PROC = subprocess.Popen(
        [MEDIAMTX_EXE, MEDIAMTX_CFG], cwd=MEDIAMTX_DIR,
        stdin=subprocess.DEVNULL, stdout=MEDIAMTX_LOG,
        stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)


def start_relay():
    """Start MediaMTX so the camera only needs one RTSP session."""
    global RELAY_PORT, RELAY_URL
    if not os.path.isfile(MEDIAMTX_EXE):
        logger.warning("mediamtx.exe not found; using the camera directly")
        return False
    chosen = None
    for candidate in range(RELAY_PORT_BASE, RELAY_PORT_BASE + 10):
        if not port_open(candidate):
            chosen = candidate
            break
    if chosen is None:
        logger.warning("no free relay port; using the camera directly")
        return False
    RELAY_PORT = chosen
    RELAY_URL = "rtsp://127.0.0.1:%d/cam" % RELAY_PORT
    write_relay_config()
    try:
        spawn_relay()
    except OSError as exc:
        logger.warning("could not start relay: %s", exc)
        return False
    for _ in range(60):
        if port_open(RELAY_PORT):
            with open(RELAY_URL_FILE, "w", encoding="utf-8") as fh:
                fh.write(RELAY_URL + "\n")
            return True
        if MEDIAMTX_PROC.poll() is not None:
            break
        time.sleep(0.1)
    logger.warning("relay did not start; using the camera directly")
    return False


def relay_supervisor():
    while True:
        time.sleep(20)
        if MEDIAMTX_PROC is None or MEDIAMTX_PROC.poll() is None:
            continue
        logger.warning("relay exited (code %s); restarting", MEDIAMTX_PROC.returncode)
        try:
            spawn_relay()
        except OSError as exc:
            logger.error("relay restart failed: %s", exc)
            continue
        for _ in range(60):
            if port_open(RELAY_PORT):
                logger.info("relay restarted on port %d", RELAY_PORT)
                break
            time.sleep(0.1)


def retention_loop():
    while True:
        cleanup_recordings()
        time.sleep(600)


def camera_online():
    try:
        sock = socket.create_connection((CAM_IP, 554), timeout=0.7)
        sock.close()
        return True
    except OSError:
        return False


def list_recordings():
    files = glob.glob(os.path.join(REC_DIR, "*.mp4"))
    files.sort(key=os.path.getmtime, reverse=True)
    out = []
    for path in files:
        try:
            stat = os.stat(path)
        except OSError:
            continue
        out.append({
            "name": os.path.basename(path),
            "size": stat.st_size,
            "date": datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        })
    return out


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DH_M6 Dashcam</title>
<style>
  :root {
    --bg:#0b0d10; --panel:#14171c; --panel2:#1b1f26; --border:#262b33;
    --text:#e8eaed; --muted:#8b93a1; --accent:#ff3b30; --good:#2ecc71;
  }
  * { box-sizing:border-box; }
  html, body { margin:0; padding:0; background:var(--bg); color:var(--text);
    font-family:"Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif; }
  .wrap { max-width:1080px; margin:0 auto; padding:20px 20px 48px; }
  header { display:flex; align-items:center; gap:14px; margin-bottom:18px; flex-wrap:wrap; }
  .logo { width:44px; height:44px; border-radius:11px; background:linear-gradient(160deg,#262b33,#14171c);
    border:1px solid var(--border); display:grid; place-items:center; font-weight:800;
    font-size:14px; letter-spacing:.5px; color:#fff; }
  .title h1 { font-size:18px; margin:0; font-weight:650; }
  .title p { margin:2px 0 0; color:var(--muted); font-size:12px; font-family:Consolas, monospace; }
  .spacer { flex:1; }
  .pill { display:flex; align-items:center; gap:8px; background:var(--panel);
    border:1px solid var(--border); padding:8px 14px; border-radius:999px;
    font-size:13px; color:var(--muted); }
  .dot { width:9px; height:9px; border-radius:50%; background:#666; flex:none; }
  .dot.on { background:var(--good); box-shadow:0 0 0 3px rgba(46,204,113,.15); }
  .dot.off { background:var(--accent); box-shadow:0 0 0 3px rgba(255,59,48,.15); }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:16px; overflow:hidden; }
  .screen { position:relative; background:#000; aspect-ratio:16/9; }
  .screen img { width:100%; height:100%; object-fit:contain; display:block; }
  .screen:fullscreen { border-radius:0; }
  .badge { position:absolute; top:12px; left:12px; display:flex; align-items:center; gap:7px;
    background:rgba(0,0,0,.55); border:1px solid rgba(255,255,255,.08);
    color:#fff; font-size:11px; font-weight:700; letter-spacing:1.5px;
    padding:5px 10px; border-radius:6px; }
  .badge .dot { width:7px; height:7px; background:var(--accent); animation:pulse 1.6s infinite; }
  @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.25; } }
  .offline-msg { position:absolute; inset:0; display:none; place-items:center;
    text-align:center; color:var(--muted); font-size:14px; line-height:1.7; }
  .offline-msg small { font-size:12px; opacity:.8; }
  .controls { display:flex; align-items:center; gap:10px; padding:14px;
    border-top:1px solid var(--border); flex-wrap:wrap; }
  .btn { appearance:none; border:1px solid var(--border); background:var(--panel2);
    color:var(--text); font:inherit; font-size:13px; font-weight:600;
    padding:9px 14px; border-radius:9px; cursor:pointer; text-decoration:none;
    display:inline-flex; align-items:center; gap:6px; }
  .btn:hover { border-color:#3a414d; background:#20252d; }
  .btn.rec { background:#3a1214; border-color:#5b1b1f; color:#ff8a84; }
  .btn.rec:hover { background:#451619; }
  .btn.rec.active { background:var(--accent); border-color:var(--accent); color:#fff; }
  .btn.ghost { background:transparent; }
  .btn.small { padding:6px 11px; font-size:12px; }
  .btn.tiny { padding:5px 9px; font-size:12px; border-radius:7px; }
  .btn.danger { color:#ff8a84; }
  .btn.danger:hover { background:#3a1214; border-color:#5b1b1f; }
  .timer { font-variant-numeric:tabular-nums; color:#ff8a84; font-weight:700; font-size:13px; }
  .list-card { margin-top:18px; }
  .list-head { display:flex; align-items:center; justify-content:space-between;
    padding:14px 16px; border-bottom:1px solid var(--border); }
  .list-head h2 { font-size:14px; margin:0; font-weight:650; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th { text-align:left; color:var(--muted); font-weight:600; font-size:11px;
    text-transform:uppercase; letter-spacing:.8px; padding:10px 16px;
    border-bottom:1px solid var(--border); }
  td { padding:11px 16px; border-bottom:1px solid #1c2027; }
  tr:last-child td { border-bottom:none; }
  td.fname { font-weight:600; font-family:Consolas, monospace; font-size:12px; }
  td.actions { text-align:right; }
  td.actions .btn { margin-left:6px; }
  .empty { text-align:center; color:var(--muted); padding:24px 0 !important; }
  .hint { color:var(--muted); font-size:12px; margin:14px 2px 0; }
  .tag { font-size:10px; color:var(--muted); border:1px solid var(--border);
    padding:2px 7px; border-radius:999px; font-weight:600; letter-spacing:.5px;
    margin-left:6px; vertical-align:middle; }
  .vision-body { padding:14px 16px 16px; }
  .vision-controls { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  select.btn { appearance:none; padding:8px 10px; cursor:pointer; }
  .vision-screen { border-radius:12px; overflow:hidden; border:1px solid var(--border);
    margin-bottom:10px; background:#000; position:relative; }
  .vision-screen img { width:100%; display:block; }
  .vision-meta { display:flex; gap:10px 14px; align-items:center; flex-wrap:wrap;
    font-size:12px; color:var(--muted); }
  .vision-dets { font-family:Consolas, monospace; color:#9fd9b0; }
  .vision-events { display:flex; gap:10px; flex-wrap:wrap; margin-top:12px; }
  .vision-events a { width:136px; color:var(--muted); font-size:11px; text-decoration:none;
    border:1px solid var(--border); border-radius:10px; overflow:hidden; background:var(--panel2); }
  .vision-events a:hover { border-color:#3a414d; }
  .vision-events img { width:100%; height:76px; object-fit:cover; display:block; }
  .vision-events span { display:block; padding:6px 8px; }
  .suspect-alert { position:fixed; top:0; left:0; right:0; z-index:9999; display:none;
    background:#c1121f; color:#fff; text-align:center; font-weight:800;
    letter-spacing:2px; padding:14px 16px; font-size:18px;
    box-shadow:0 8px 30px rgba(0,0,0,.55); animation:suspectFlash 1s infinite; }
  .suspect-alert span { display:block; font-size:12px; font-weight:600;
    letter-spacing:1px; opacity:.92; margin-top:3px; }
  @keyframes suspectFlash { 0%,100% { background:#c1121f; } 50% { background:#7a0b12; } }
  .suspect-line { font-size:12px; color:var(--muted); margin-top:8px; }
  .suspect-line b { color:#ff8a84; }
  @media (max-width:640px) {
    .wrap { padding:14px 14px 40px; }
    .screen { aspect-ratio:auto; height:52vw; min-height:220px; }
    td.fname { word-break:break-all; }
    th:nth-child(2), td:nth-child(2) { display:none; }
  }
</style>
</head>
<body>
<div id="suspectAlert" class="suspect-alert">SUSPECT DETECTED<span id="suspectScore"></span></div>
<div class="wrap">
  <header>
    <div class="logo">M6</div>
    <div class="title">
      <h1>DH_M6 Dashcam</h1>
      <p id="camUrl">rtsp://192.168.1.1/liveRTSP/av4</p>
    </div>
    <div class="spacer"></div>
    <div class="pill"><span id="statusDot" class="dot"></span><span id="statusText">Checking...</span></div>
  </header>

  <div class="card">
    <div class="screen" id="screen">
      <img id="feed" alt="Live dashcam feed">
      <div class="badge"><span class="dot"></span> LIVE</div>
      <div class="offline-msg" id="offlineMsg">Camera stream unavailable<br><small>Make sure this PC is still connected to the DH_M6 Wi-Fi.</small></div>
    </div>
    <div class="controls">
      <button id="snapBtn" class="btn" type="button">Snapshot</button>
      <button id="recBtn" class="btn rec" type="button">Start Recording</button>
      <span id="recTimer" class="timer"></span>
      <div class="spacer"></div>
      <button id="folderBtn" class="btn ghost" type="button">Open Recordings Folder</button>
      <button id="fsBtn" class="btn ghost" type="button">Fullscreen</button>
    </div>
  </div>

  <div class="card list-card">
    <div class="list-head">
      <h2>AI Vision<span class="tag">YOLOv4</span></h2>
      <div class="vision-controls">
        <select id="visionModel" class="btn small" title="Detection model">
          <option value="fast">Fast · YOLOv4-tiny 416</option>
          <option value="accurate">Accurate · YOLOv4 512</option>
        </select>
        <button id="visionBtn" class="btn ghost small" type="button">Enable AI Vision</button>
      </div>
    </div>
    <div class="vision-body">
      <div class="screen vision-screen" id="visionScreen" hidden>
        <img id="visionFeed" alt="AI detection view">
      </div>
      <div class="vision-meta">
        <span id="visionStatus">Checking...</span>
        <span id="visionDets" class="vision-dets"></span>
      </div>
      <div class="suspect-line" id="suspectStatus">Suspect watch: checking...</div>
      <div id="visionEvents" class="vision-events"></div>
    </div>
  </div>

  <div class="card list-card">
    <div class="list-head">
      <h2>Recordings</h2>
      <button id="refreshBtn" class="btn ghost small" type="button">Refresh</button>
    </div>
    <table>
      <thead>
        <tr><th>File</th><th>Size</th><th>Date</th><th style="text-align:right">Actions</th></tr>
      </thead>
      <tbody id="recBody">
        <tr><td colspan="4" class="empty">No recordings yet</td></tr>
      </tbody>
    </table>
  </div>
  <p class="hint">Live video is relayed from the camera's RTSP stream. Recordings are saved as 5-minute MP4 segments with audio in the <b>recordings</b> folder. Segments older than 7 days (or beyond 50 GB) are deleted automatically. AI Vision runs locally on a second relay connection: Fast (YOLOv4-tiny) for speed or Accurate (full YOLOv4, ~2 fps) for harder scenes. Detection snapshots are saved to the <b>vision_events</b> folder.</p>
</div>

<script>
const $ = (id) => document.getElementById(id);
const feed = $('feed');
const visionFeed = $('visionFeed');
const visionModel = $('visionModel');
let retryTimer = null;

function attachStream() {
  feed.src = '/stream.mjpg?t=' + Date.now();
}

feed.addEventListener('error', () => {
  $('offlineMsg').style.display = 'grid';
  clearTimeout(retryTimer);
  retryTimer = setTimeout(attachStream, 3000);
});
attachStream();

function formatElapsed(sec) {
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  const mm = String(m).padStart(2, '0');
  const ss = String(s).padStart(2, '0');
  return h ? h + ':' + mm + ':' + ss : mm + ':' + ss;
}

function esc(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function fmtSize(bytes) {
  if (bytes >= 1024 * 1024 * 1024) return (bytes / (1024 * 1024 * 1024)).toFixed(2) + ' GB';
  if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  return Math.max(1, Math.round(bytes / 1024)) + ' KB';
}

async function refreshStatus() {
  try {
    const res = await fetch('/status', { cache: 'no-store' });
    const s = await res.json();
    $('statusDot').className = 'dot ' + (s.camera_online ? (s.live ? 'on' : '') : 'off');
    $('statusText').textContent = s.camera_online ? (s.live ? 'Camera online' : 'Connecting...') : 'Camera offline';
    $('offlineMsg').style.display = s.live ? 'none' : 'grid';
    $('camUrl').textContent = s.rtsp;
    const recBtn = $('recBtn');
    if (s.recording) {
      recBtn.textContent = 'Stop Recording';
      recBtn.classList.add('active');
      $('recTimer').textContent = formatElapsed(s.elapsed);
    } else {
      recBtn.textContent = 'Start Recording';
      recBtn.classList.remove('active');
      $('recTimer').textContent = '';
    }
  } catch (e) {
    $('statusDot').className = 'dot off';
    $('statusText').textContent = 'Dashboard offline';
  }
}

async function loadRecordings() {
  try {
    const res = await fetch('/recordings', { cache: 'no-store' });
    const list = await res.json();
    const body = $('recBody');
    if (!list.length) {
      body.innerHTML = '<tr><td colspan="4" class="empty">No recordings yet</td></tr>';
      return;
    }
    body.innerHTML = list.map((f) => {
      const safe = encodeURIComponent(f.name);
      return '<tr>' +
        '<td class="fname">' + esc(f.name) + '</td>' +
        '<td>' + fmtSize(f.size) + '</td>' +
        '<td>' + esc(f.date) + '</td>' +
        '<td class="actions">' +
          '<a class="btn tiny" href="/recordings/' + safe + '" target="_blank" rel="noopener">Play</a>' +
          '<a class="btn tiny ghost" href="/recordings/' + safe + '?dl=1">Download</a>' +
          '<button class="btn tiny danger" data-name="' + esc(f.name) + '" type="button">Delete</button>' +
        '</td></tr>';
    }).join('');
    body.querySelectorAll('button[data-name]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        if (!confirm('Delete ' + btn.dataset.name + '?')) return;
        await fetch('/recordings/' + encodeURIComponent(btn.dataset.name) + '/delete', { method: 'POST' });
        loadRecordings();
      });
    });
  } catch (e) { /* dashboard unreachable */ }
}

let visionEventsSig = '';
let suspectWasActive = false;

function beepSuspect() {
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    const ctx = window.__suspectAudio || (window.__suspectAudio = new Ctx());
    if (ctx.state === 'suspended') ctx.resume();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'square';
    osc.frequency.setValueAtTime(900, ctx.currentTime);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.frequency.setValueAtTime(650, ctx.currentTime + 0.18);
    osc.stop(ctx.currentTime + 0.38);
  } catch (e) { /* audio blocked until user interaction */ }
}

function visionSetEnabledUI(s) {
  const btn = $('visionBtn');
  btn.textContent = s.running ? 'Disable AI Vision' : 'Enable AI Vision';
  btn.className = 'btn small ' + (s.running ? 'danger' : 'ghost');
  btn.disabled = s.available === false;
  visionModel.disabled = s.available === false;
  if (s.model_key && document.activeElement !== visionModel) visionModel.value = s.model_key;
  $('visionScreen').hidden = !s.running;
  if (s.running) {
    if (!visionFeed.getAttribute('src')) visionFeed.src = '/vision.mjpg?t=' + Date.now();
  } else if (visionFeed.getAttribute('src')) {
    visionFeed.removeAttribute('src');
  }
  let text;
  if (!s.available) {
    text = s.error || 'AI vision unavailable';
  } else if (s.running) {
    text = (s.model || 'Model') + ' · ' + (s.fps || 0) + ' fps · ' + (s.infer_ms || 0) + ' ms/frame';
    text += s.frame && s.frame[0] ? ' · ' + s.frame[0] + 'x' + s.frame[1] : ' · waiting for stream';
    text += ' · ' + (s.event_count || 0) + ' event snapshots';
    if (s.error) text += ' · ' + s.error;
  } else {
    text = 'Off · ' + (s.event_count || 0) + ' event snapshots saved';
  }
  $('visionStatus').textContent = text;
  const dets = s.detections || [];
  $('visionDets').textContent = dets.length
    ? 'now: ' + dets.map((d) => d.label + ' ' + d.score).join(', ') : '';

  const active = !!s.suspect_detected;
  const alertBox = $('suspectAlert');
  if (active) {
    alertBox.style.display = 'block';
    $('suspectScore').textContent = s.suspect_score
      ? 'Face match ' + (s.suspect_score * 100).toFixed(0) + '%'
      : '';
    if (!suspectWasActive) beepSuspect();
  } else {
    alertBox.style.display = 'none';
  }
  suspectWasActive = active;

  const suspectLine = $('suspectStatus');
  if (s.suspect_error) {
    suspectLine.innerHTML = '<b>Suspect watch error:</b> ' + esc(s.suspect_error);
  } else if (s.suspect_enrolled) {
    suspectLine.innerHTML = 'Suspect watch: <b>active</b> · ' +
      (s.suspect_photos || 0) + ' enrolled photos · threshold ' +
      Number(s.suspect_threshold || 0).toFixed(2) +
      (s.faces ? ' · ' + s.faces + ' face(s) in frame' : '');
  } else {
    suspectLine.textContent = 'Suspect watch: not enrolled';
  }
}

async function loadVisionEvents() {
  try {
    const res = await fetch('/vision/events', { cache: 'no-store' });
    const list = await res.json();
    const sig = list.map((e) => e.name).join('|');
    if (sig === visionEventsSig) return;
    visionEventsSig = sig;
    const box = $('visionEvents');
    if (!list.length) {
      box.innerHTML = '<span class="hint" style="margin:0">No detections yet</span>';
      return;
    }
    box.innerHTML = list.slice(0, 12).map((e) => {
      const safe = encodeURIComponent(e.name);
      const url = '/vision/events/' + safe;
      return '<a href="' + url + '" target="_blank" rel="noopener">' +
        '<img loading="lazy" src="' + url + '" alt="' + esc(e.label) + ' detection">' +
        '<span>' + esc(e.label) + ' · ' + esc(e.date.slice(11)) + '</span></a>';
    }).join('');
  } catch (e) { /* dashboard unreachable */ }
}

async function refreshVision() {
  try {
    const res = await fetch('/vision', { cache: 'no-store' });
    const s = await res.json();
    visionSetEnabledUI(s);
    loadVisionEvents();
  } catch (e) {
    $('visionStatus').textContent = 'Vision status unavailable';
  }
}

$('visionBtn').addEventListener('click', async () => {
  const stopping = $('visionBtn').classList.contains('danger');
  $('visionBtn').disabled = true;
  visionModel.disabled = true;
  try {
    const options = stopping
      ? { method: 'POST' }
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: visionModel.value }),
        };
    const res = await fetch(stopping ? '/vision/stop' : '/vision/start', options);
    const data = await res.json();
    if (!data.ok && data.message) alert(data.message);
  } catch (e) {
    alert('Dashboard server unreachable');
  }
  $('visionBtn').disabled = false;
  visionModel.disabled = false;
  refreshVision();
});

visionModel.addEventListener('change', async () => {
  visionModel.disabled = true;
  try {
    const res = await fetch('/vision/model', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: visionModel.value }),
    });
    const data = await res.json();
    if (!data.ok && data.message) alert(data.message);
  } catch (e) {
    alert('Dashboard server unreachable');
  }
  visionModel.disabled = false;
  setTimeout(refreshVision, 800);
});

$('recBtn').addEventListener('click', async () => {
  const stopping = $('recBtn').classList.contains('active');
  $('recBtn').disabled = true;
  try {
    const res = await fetch(stopping ? '/record/stop' : '/record/start', { method: 'POST' });
    const data = await res.json();
    if (!data.ok && data.message) alert(data.message);
  } catch (e) {
    alert('Dashboard server unreachable');
  }
  $('recBtn').disabled = false;
  refreshStatus();
  loadRecordings();
});

$('snapBtn').addEventListener('click', () => {
  window.location.href = '/snapshot.jpg?t=' + Date.now();
});

$('folderBtn').addEventListener('click', () => {
  fetch('/open_folder', { method: 'POST' }).catch(() => {});
});

$('fsBtn').addEventListener('click', () => {
  const el = $('screen');
  if (!document.fullscreenElement) {
    if (el.requestFullscreen) el.requestFullscreen();
  } else if (document.exitFullscreen) {
    document.exitFullscreen();
  }
});

$('refreshBtn').addEventListener('click', loadRecordings);

refreshStatus();
loadRecordings();
refreshVision();
setInterval(refreshStatus, 2000);
setInterval(loadRecordings, 15000);
setInterval(refreshVision, 3000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "DashcamDashboard/1.0"

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return {}
        if length <= 0 or length > 65536:
            return {}
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _html(self, markup):
        body = markup.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _status(self):
        rec = RECORDER.status()
        return {
            "camera_online": camera_online(),
            "live": BROKER.alive(),
            "rtsp": CAM_RTSP,
            "relay": RELAY_URL if STREAM_URL == RELAY_URL else None,
            "recording": rec["recording"],
            "elapsed": rec["elapsed"],
            "current_file": rec["file"],
            "recordings_count": len(list_recordings()),
            "vision": bool(VISION is not None and VISION.running()),
        }

    def _stream(self):
        q = BROKER.subscribe()
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while True:
                try:
                    jpeg = q.get(timeout=5)
                except queue.Empty:
                    if not BROKER.alive():
                        break
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n")
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            pass
        finally:
            BROKER.unsubscribe(q)

    def _snapshot(self):
        jpeg = BROKER.latest
        if not jpeg:
            self._json(503, {"ok": False, "message": "No live frame available"})
            return
        name = "snapshot_%s.jpg" % time.strftime("%Y%m%d_%H%M%S")
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(jpeg)))
        self.send_header("Content-Disposition", 'attachment; filename="%s"' % name)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(jpeg)

    def _vision_payload(self):
        models = vision_mod.model_options() if vision_mod else []
        saved_model = load_settings().get("vision_model", vision_mod.DEFAULT_MODEL if vision_mod else None)
        if VISION is None:
            self._json(200, {
                "available": False,
                "running": False,
                "model": None,
                "model_key": saved_model,
                "models": models,
                "error": VISION_IMPORT_ERROR or "AI vision needs the local relay (camera direct mode active).",
                "detections": [],
                "event_count": vision_mod.count_events() if vision_mod else 0,
            })
            return
        payload = VISION.status()
        payload["available"] = True
        payload["models"] = models
        self._json(200, payload)

    def _vision_stream(self):
        if VISION is None:
            self._json(404, {"ok": False, "message": "AI vision unavailable"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        last = None
        try:
            while True:
                jpeg = VISION.latest_jpeg()
                if jpeg is None:
                    if not VISION.running():
                        break
                    time.sleep(0.2)
                    continue
                if jpeg is last:
                    time.sleep(0.05)
                    continue
                last = jpeg
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n")
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            pass

    def _vision_event_file(self, name):
        name = os.path.basename(name)
        if vision_mod is None or not re.fullmatch(r"[A-Za-z0-9_.-]+\.jpg", name):
            self._json(404, {"ok": False, "message": "Event snapshot not found"})
            return
        path = os.path.join(vision_mod.EVENT_DIR, name)
        if not os.path.isfile(path):
            self._json(404, {"ok": False, "message": "Event snapshot not found"})
            return
        try:
            with open(path, "rb") as fh:
                body = fh.read()
        except OSError as exc:
            self._json(500, {"ok": False, "message": str(exc)})
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=86400")
        self.end_headers()
        self.wfile.write(body)

    def _recording_file(self, name, download):
        name = os.path.basename(name)
        path = os.path.join(REC_DIR, name)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.mp4", name) or not os.path.isfile(path):
            self._json(404, {"ok": False, "message": "Recording not found"})
            return
        size = os.path.getsize(path)
        start, end = 0, size - 1
        range_header = self.headers.get("Range")
        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if match:
                if match.group(1):
                    start = int(match.group(1))
                if match.group(2):
                    end = int(match.group(2))
                start = max(0, start)
                end = min(end, size - 1)
        if start > end:
            self.send_response(416)
            self.send_header("Content-Range", "bytes */%d" % size)
            self.end_headers()
            return
        length = end - start + 1
        self.send_response(206 if range_header else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if range_header:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="%s"' % name)
        self.end_headers()
        try:
            with open(path, "rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            self._html(HTML_PAGE)
        elif path == "/stream.mjpg":
            self._stream()
        elif path == "/snapshot.jpg":
            self._snapshot()
        elif path == "/status":
            self._json(200, self._status())
        elif path == "/vision":
            self._vision_payload()
        elif path == "/vision.mjpg":
            self._vision_stream()
        elif path == "/vision/events":
            self._json(200, vision_mod.list_events() if vision_mod else [])
        elif path.startswith("/vision/events/"):
            self._vision_event_file(unquote(path[len("/vision/events/"):]))
        elif path == "/recordings":
            self._json(200, list_recordings())
        elif path.startswith("/recordings/"):
            name = unquote(path[len("/recordings/"):])
            download = "dl=1" in parsed.query
            self._recording_file(name, download)
        else:
            self._json(404, {"ok": False, "message": "Not found"})

    def do_POST(self):
        global VISION
        path = urlparse(self.path).path
        if path == "/record/start":
            ok, message = RECORDER.start()
            self._json(200, {"ok": ok, "message": message})
        elif path == "/record/stop":
            ok, message = RECORDER.stop()
            self._json(200, {"ok": ok, "message": message})
        elif path == "/vision/start":
            if VISION is None:
                self._json(400, {"ok": False, "message": VISION_IMPORT_ERROR or "AI vision needs the local relay (camera direct mode active)."})
            else:
                body = self._read_json()
                model_key = body.get("model") or load_settings().get("vision_model") or vision_mod.DEFAULT_MODEL
                if model_key not in vision_mod.MODELS:
                    model_key = vision_mod.DEFAULT_MODEL
                if VISION.model != model_key:
                    if VISION.running():
                        VISION.stop()
                    VISION = vision_mod.VisionWorker(STREAM_URL, logger, model_key)
                ok, message = VISION.start()
                if ok:
                    settings = load_settings()
                    settings["vision_enabled"] = True
                    settings["vision_model"] = model_key
                    save_settings(settings)
                logger.info("vision start request (%s): %s", model_key, message)
                self._json(200 if ok else 400, {"ok": ok, "message": message})
        elif path == "/vision/model":
            if VISION is None:
                self._json(400, {"ok": False, "message": "AI vision unavailable"})
            else:
                body = self._read_json()
                model_key = body.get("model")
                if model_key not in vision_mod.MODELS:
                    self._json(400, {"ok": False, "message": "Unknown model"})
                else:
                    settings = load_settings()
                    settings["vision_model"] = model_key
                    save_settings(settings)
                    restarted = False
                    if VISION.model != model_key:
                        was_running = VISION.running()
                        if was_running:
                            VISION.stop()
                        VISION = vision_mod.VisionWorker(STREAM_URL, logger, model_key)
                        if was_running:
                            ok, message = VISION.start()
                            restarted = ok
                            logger.info("vision model switch (%s): %s", model_key, message)
                    self._json(200, {"ok": True, "model": model_key, "restarted": restarted})
        elif path == "/vision/stop":
            if VISION is None:
                self._json(400, {"ok": False, "message": "AI vision unavailable"})
            else:
                ok, message = VISION.stop()
                set_vision_enabled(False)
                logger.info("vision stop request: %s", message)
                self._json(200, {"ok": ok, "message": message})
        elif path == "/open_folder":
            try:
                subprocess.Popen(["explorer", REC_DIR])
                self._json(200, {"ok": True})
            except OSError as exc:
                self._json(500, {"ok": False, "message": str(exc)})
        elif path.startswith("/recordings/") and path.endswith("/delete"):
            name = os.path.basename(unquote(path[len("/recordings/"):-len("/delete")]))
            target = os.path.join(REC_DIR, name)
            if re.fullmatch(r"[A-Za-z0-9_.-]+\.mp4", name) and os.path.isfile(target):
                try:
                    os.remove(target)
                    self._json(200, {"ok": True})
                except OSError as exc:
                    self._json(500, {"ok": False, "message": str(exc)})
            else:
                self._json(404, {"ok": False, "message": "Recording not found"})
        else:
            self._json(404, {"ok": False, "message": "Not found"})


def main():
    global BROKER, STREAM_URL, VISION

    try:
        os.remove(RELAY_URL_FILE)
    except OSError:
        pass
    STREAM_URL = RELAY_URL if start_relay() else CAM_RTSP
    if vision_mod is not None and STREAM_URL == RELAY_URL:
        VISION = vision_mod.VisionWorker(
            STREAM_URL, logger,
            load_settings().get("vision_model") or vision_mod.DEFAULT_MODEL)
        if load_settings().get("vision_enabled"):
            ok, message = VISION.start()
            logger.info("vision auto-start: %s", message)
    BROKER = FrameBroker(STREAM_URL)
    threading.Thread(target=relay_supervisor, daemon=True).start()
    threading.Thread(target=retention_loop, daemon=True).start()

    server = None
    port = None
    for candidate in range(DEFAULT_PORT, DEFAULT_PORT + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
            port = candidate
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit("No free port found starting at %d" % DEFAULT_PORT)
    server.daemon_threads = True

    with open(PID_FILE, "w", encoding="utf-8") as fh:
        fh.write(str(os.getpid()))

    url = "http://127.0.0.1:%d" % port
    logger.info("dashboard starting on %s", url)
    logger.info("camera: %s", CAM_RTSP)
    logger.info("relay: %s", RELAY_URL if STREAM_URL == RELAY_URL else "none (direct camera)")
    logger.info("vision: %s", "available" if VISION is not None else "unavailable")
    logger.info("ffmpeg: %s", FFMPEG)
    logger.info("recordings: %s", REC_DIR)
    print("DH_M6 Dashcam dashboard")
    print("  Dashboard : %s" % url)
    print("  Camera    : %s" % CAM_RTSP)
    print("  Relay     : %s" % (RELAY_URL if STREAM_URL == RELAY_URL else "none (direct camera)"))
    print("  AI vision : %s" % ("available (toggle in dashboard)" if VISION is not None else "unavailable"))
    print("  ffmpeg    : %s" % FFMPEG)
    print("  Recordings: %s" % REC_DIR)
    print("Close this window to stop the dashboard.")
    if not NO_BROWSER:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        logger.info("dashboard stopping")
        BROKER._stop = True
        if VISION is not None:
            try:
                VISION.stop()
            except Exception:
                pass
        RECORDER.kill()
        if MEDIAMTX_PROC is not None:
            try:
                MEDIAMTX_PROC.terminate()
                MEDIAMTX_PROC.wait(timeout=5)
            except Exception:
                try:
                    MEDIAMTX_PROC.kill()
                except OSError:
                    pass
        server.server_close()
        for path in (PID_FILE, RELAY_URL_FILE):
            try:
                os.remove(path)
            except OSError:
                pass
        if MEDIAMTX_LOG is not None:
            try:
                MEDIAMTX_LOG.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
