#!/usr/bin/env python3
"""
WYSH step 1 - camera bring-up + live view in your PC's browser.

Runs on the Raspberry Pi (headless / SSH is fine).
  - streams the Pi camera as MJPEG on http://<pi-ip>:8000
  - draws a vertical angle grid (azimuth, 0 deg = camera straight ahead, + = right)
  - click anywhere on the video -> the page shows the azimuth of that pixel
  - mouse wheel = digital ZOOM toward the cursor (the beamformer's audio zoom follows, see wysh_av.py)

Video source: the Pi camera (CSI) OR a phone / IP camera streaming over Wi-Fi.
Set CAMERA_SOURCE below.

Latency (what was wrong before): the stream was 1280x720 q70 = ~20 Mbit/s, and Linux lets a TCP socket buffer up to
4 MB, so whenever Wi-Fi was slower than that the Pi silently queued ~1-2 s of old frames.  Picamera2 also kept
up to 6 captured frames queued.  Now: smaller/lighter JPEGs, a tiny send buffer (a slow client makes us SKIP
frames instead of queueing them), a 3-frame camera queue, and no encoding while nobody is watching.

Install once:   sudo apt install -y python3-picamera2 python3-opencv
Run:            python3 wysh_camera_view.py
Open on PC:     http://<pi-ip>:8000        (find the IP with:  hostname -I)
"""
import os
# low-latency FFmpeg options for phone / IP-camera streams (must be set before cv2 is imported)
os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'fflags;nobuffer|flags;low_delay|probesize;32768|analyzeduration;0')

import math
import socket
import subprocess
import threading
import time
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import cv2

# =============================== CONFIG ===============================
CAMERA_SOURCE = 'http://10.51.65.61:8080/video'
                                # '/dev/video0'         = phone/webcam over USB (UVC "Webcam" mode)
                                # 'http://127.0.0.1:8080/video' = IP Webcam through `adb forward` (USB cable)
                                # 'http://<phone-ip>:8080/video' = phone over Wi-Fi
CAMERA_SIZE = (1280, 720)       # width, height captured from the camera
CAMERA_HFOV_DEG = 62.2          # HORIZONTAL field of view of YOUR camera in this mode.
                                # 62.2 = Camera Module v2 full-width modes. CALIBRATE IT (see notes).
CAMERA_ROTATE_180 = False       # True if the image arrives upside down
HTTP_PORT = 8000
STREAM_WIDTH = 640              # width of the picture sent to the browser (height follows the camera's aspect ratio)
JPEG_QUALITY = 40               # 55 @ 960 px ~ 40 KB/frame ~ 9 Mbit/s at 30 fps  (was 70 @ 1280 = 20 Mbit/s)
STREAM_FPS_MAX = 10             # lower it (20-25) if the picture still lags over weak Wi-Fi
STREAM_SNDBUF = 32768           # TCP send buffer per viewer; small on purpose (a big one hides seconds of lag)
GRID_STEP_DEG = 10

cv2.setNumThreads(2)            # leave CPU for the audio DSP


# ============================ PIXEL <-> ANGLE =========================
def x_to_az(x_norm, hfov_deg=None):
    """x_norm: 0 (left edge) .. 1 (right edge) of the image -> azimuth in degrees (+ = right)."""
    hfov = CAMERA_HFOV_DEG if hfov_deg is None else hfov_deg
    return math.degrees(math.atan((x_norm - 0.5) * 2.0 * math.tan(math.radians(hfov / 2.0))))


def az_to_x(az_deg, hfov_deg=None):
    """azimuth in degrees -> x_norm (0..1, may fall outside if beyond the field of view)."""
    hfov = CAMERA_HFOV_DEG if hfov_deg is None else hfov_deg
    return 0.5 + math.tan(math.radians(az_deg)) / (2.0 * math.tan(math.radians(hfov / 2.0)))


def _x0():
    """left edge (fraction of full width) of the visible window"""
    return min(max(view_cx - 0.5 / view_zoom, 0.0), 1.0 - 1.0 / view_zoom)


def view_x_to_az(xv):
    """x in the DISPLAYED (possibly zoomed) video, 0..1 -> azimuth in degrees"""
    return x_to_az(_x0() + xv / view_zoom)


def az_to_view_x(az_deg):
    """azimuth -> x in the displayed video (0..1; outside that range = not visible)"""
    return (az_to_x(az_deg) - _x0()) * view_zoom


def apply_zoom(frame):
    """Digital zoom + downscale to the stream size in ONE resize (crop first, so zoom keeps full detail)."""
    h, w = frame.shape[:2]
    ow = STREAM_WIDTH
    oh = int(round(h * ow / w))
    if view_zoom <= 1.0001:
        crop = frame
    else:
        cw, ch = w / view_zoom, h / view_zoom
        xs = int(round(_x0() * w))
        ys = int(round((h - ch) / 2))
        crop = frame[ys:ys + int(round(ch)), xs:xs + int(round(cw))]
    return cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_LINEAR)


# =============================== STATE ================================
selected_az = None
click_callback = None      # set by wysh_av.py: called with the clicked azimuth (degrees)
zoom_callback = None       # set by wysh_av.py: called with the new zoom factor
overlay_hook = None        # set by wysh_av.py: fn(img) draws extra things (sound map) on the frame
extra_routes = {}          # set by wysh_av.py: {'/path': fn(query_dict) -> dict}
ZOOM_MAX = 4.0
view_zoom = 1.0            # digital zoom factor of the displayed video
view_cx = 0.5              # centre of the zoomed window, as a fraction of the full frame width
frame_lock = threading.Condition()
latest_jpeg = None
frame_counter = 0
fps = 0.0
enc_ms = 0.0               # time spent on zoom + overlay + JPEG per frame
clients = 0                # browsers currently watching /stream


def draw_overlay(img):
    h, w = img.shape[:2]
    half = CAMERA_HFOV_DEG / 2.0
    k = int(half // GRID_STEP_DEG) * GRID_STEP_DEG
    for az in range(-k, k + 1, GRID_STEP_DEG):
        x = int(az_to_view_x(az) * w)
        if not 0 <= x < w:
            continue
        col = (0, 255, 255) if az == 0 else (255, 255, 255)
        cv2.line(img, (x, 0), (x, h), col, 2 if az == 0 else 1)
        cv2.putText(img, f"{az:+d}", (x + 4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    if overlay_hook:
        overlay_hook(img)
    if selected_az is not None:
        x = int(az_to_view_x(selected_az) * w)
        if 0 <= x < w:
            cv2.line(img, (x, 0), (x, h), (0, 0, 255), 3)
        cv2.putText(img, f"target {selected_az:+.1f} deg", (10, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"ZOOM {view_zoom:.1f}x", (w - 150, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(img, f"{fps:4.1f} fps  enc {enc_ms:3.0f} ms  HFOV {CAMERA_HFOV_DEG:g}", (w - 330, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return img


class PiCameraSource:
    def __init__(self):
        from picamera2 import Picamera2
        kwargs = {}
        if CAMERA_ROTATE_180:
            from libcamera import Transform
            kwargs['transform'] = Transform(hflip=1, vflip=1)
        self.cam = Picamera2()
        # buffer_count=3 + queue=False: capture_array() returns a FRESH frame instead of one of up to 6 queued old ones
        try:
            cfg = self.cam.create_video_configuration(
                main={"size": CAMERA_SIZE, "format": "RGB888"}, buffer_count=3, queue=False, **kwargs)
        except TypeError:                                    # older picamera2 without these options
            cfg = self.cam.create_video_configuration(main={"size": CAMERA_SIZE, "format": "RGB888"}, **kwargs)
        self.cam.configure(cfg)
        self.cam.start()

    def read(self):
        return self.cam.capture_array()          # "RGB888" is BGR byte order = what OpenCV wants


class NetworkSource:
    """Phone / USB webcam / IP camera. A background thread always keeps only the NEWEST frame (low latency)."""
    def __init__(self, url):
        self.url = url
        self.frame = None
        self.fresh = False
        self.lock = threading.Lock()
        threading.Thread(target=self._grab, daemon=True).start()

    def _ensure_adb_forward(self):
        """If the URL points at localhost (phone over USB via adb), (re)create the adb port forward.
        Harmless when it already exists; heals the forward after a USB blip."""
        u = urlparse(str(self.url))
        if u.hostname in ('127.0.0.1', 'localhost') and u.port:
            try:
                subprocess.run(['adb', 'forward', f'tcp:{u.port}', f'tcp:{u.port}'],
                               capture_output=True, timeout=5)
            except Exception:
                pass

    def _grab(self):
        while True:
            self._ensure_adb_forward()
            if isinstance(self.url, int) or str(self.url).startswith('/dev/video'):
                cap = cv2.VideoCapture(self.url, cv2.CAP_V4L2)          # USB webcam / phone in Webcam mode
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
            else:
                cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)         # HTTP / RTSP stream
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(self.url)                     # fall back to default backend
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                print(f"cannot open {self.url} - retrying in 2 s (cable? phone mode/app running? adb forward done?)")
                time.sleep(2)
                continue
            print(f"connected to {self.url}")
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                with self.lock:
                    self.frame, self.fresh = f, True
            cap.release()
            print("stream lost - reconnecting")
            time.sleep(1)

    def read(self):
        while True:
            with self.lock:
                if self.fresh:
                    f, self.fresh = self.frame, False
                    break
            time.sleep(0.003)
        if CAMERA_ROTATE_180:
            f = cv2.rotate(f, cv2.ROTATE_180)
        return f                                   # no extra resize here: apply_zoom() crops + downsizes once


def camera_loop():
    global latest_jpeg, frame_counter, fps, enc_ms
    src = PiCameraSource() if CAMERA_SOURCE == 'picamera' else NetworkSource(CAMERA_SOURCE)
    print(f"video source: {CAMERA_SOURCE}")
    t0, n = time.time(), 0
    last_enc = 0.0
    min_dt = 0.85 / STREAM_FPS_MAX                # 15% tolerance so camera timing jitter does not skip frames
    while True:
        raw = src.read()                           # always take the newest frame, even if we then skip it
        now = time.time()
        if clients == 0:                           # nobody watching: do not burn CPU the audio DSP needs
            time.sleep(0.02)
            continue
        if now - last_enc < min_dt:
            continue
        last_enc = now
        te = time.perf_counter()
        frame = draw_overlay(apply_zoom(raw))
        ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            continue
        enc_ms = 0.9 * enc_ms + 0.1 * (time.perf_counter() - te) * 1000.0
        with frame_lock:
            latest_jpeg = jpg.tobytes()
            frame_counter += 1
            frame_lock.notify_all()
        n += 1
        if time.time() - t0 >= 2.0:
            fps = n / (time.time() - t0)
            t0, n = time.time(), 0


# ============================== WEB SERVER ============================
PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>WYSH camera</title></head>
<body style="margin:0;background:#111;color:#eee;font-family:sans-serif">
<img id="v" src="/stream" style="width:100%;max-width:1280px;display:block;cursor:crosshair">
<div id="info" style="padding:10px;font-size:18px">Click the video to pick a direction</div>
<script>
const v=document.getElementById('v'), info=document.getElementById('info');
v.addEventListener('click', async e=>{
  const r=v.getBoundingClientRect(); const x=(e.clientX-r.left)/r.width;
  const j=await (await fetch('/click?x='+x)).json();
  info.textContent='azimuth '+j.az.toFixed(1)+' deg   (x = '+x.toFixed(3)+')';
});
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        global selected_az, view_cx, view_zoom, clients
        u = urlparse(self.path)
        if u.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Content-Length', str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
        elif u.path == '/click':
            try:
                x = min(max(float(parse_qs(u.query)['x'][0]), 0.0), 1.0)
            except (KeyError, ValueError):
                self.send_error(400)
                return
            xo = _x0() + x / view_zoom
            view_cx = xo
            selected_az = x_to_az(xo)
            body = json.dumps({'az': selected_az}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            print(f"click x={x:.3f} -> azimuth {selected_az:+.1f} deg")
            if click_callback:
                click_callback(selected_az)
        elif u.path == '/stream':
            try:                                   # small send buffer: a slow viewer makes us skip frames, not queue them
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, STREAM_SNDBUF)
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache, no-store')
            self.end_headers()
            last = -1
            clients += 1
            try:
                while True:
                    with frame_lock:
                        while frame_counter == last or latest_jpeg is None:
                            frame_lock.wait(1.0)
                        last = frame_counter
                        jpg = latest_jpeg
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                     + str(len(jpg)).encode() + b'\r\n\r\n' + jpg + b'\r\n')
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                clients -= 1
        elif u.path == '/zoom':
            q = parse_qs(u.query)
            try:
                if 'reset' in q:
                    view_zoom, view_cx = 1.0, 0.5
                else:
                    x = min(max(float(q.get('x', ['0.5'])[0]), 0.0), 1.0)
                    d = float(q.get('dir', ['0'])[0])
                    view_cx = _x0() + x / view_zoom              # zoom toward the cursor
                    selected_az = x_to_az(view_cx)
                    view_zoom = min(max(view_zoom * (1.25 if d > 0 else 0.8), 1.0), ZOOM_MAX)
                    if view_zoom <= 1.0001:
                        view_zoom, view_cx = 1.0, 0.5
            except ValueError:
                self.send_error(400)
                return
            if zoom_callback:
                zoom_callback(view_zoom)
            if click_callback and selected_az is not None and 'reset' not in q:
                click_callback(selected_az)
            body = json.dumps({'zoom': view_zoom, 'az': selected_az if selected_az is not None else 0.0}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path in extra_routes:
            body = json.dumps(extra_routes[u.path](parse_qs(u.query))).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)


def main():
    threading.Thread(target=camera_loop, daemon=True).start()
    srv = ThreadingHTTPServer(('0.0.0.0', HTTP_PORT), Handler)
    srv.daemon_threads = True
    print(f"open  http://<pi-ip>:{HTTP_PORT}   (pi-ip: run `hostname -I`)   Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
