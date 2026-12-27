#!/usr/bin/env python3
"""
WYSH beamformer - Raspberry Pi side
FPGA (Tang Nano 9K) --UART 3 Mbaud--> Pi --> beamformer + audio ZOOM --> headphones

Stream format sent by the FPGA (one frame per audio sample):
    0xA5 | ch0_hi ch0_lo | ch1_hi ch1_lo | ... | ch7_hi ch7_lo     (17 bytes, int16 big-endian)
    ch0..ch5 = mics 0..5 (D0..D2),  ch6 = empty slot,  ch7 = centre mic (D3)

What the DSP does
    1. beam   : 'sd'   = super-directive beamformer (fixed, robust, sharpest that is still safe)   <- default
                'mvdr' = adaptive null-steering (strongest on a single interferer, fragile if the
                         geometry below is not exactly right - it can cancel the talker you want)
                'das'  = delay-and-sum (very wide on a 9 cm array - mostly for comparison)
    2. zoom   : spatial filter on every time-frequency bin.  It measures how well the phases across the
                mics match the steered direction, *normalised per frequency* so it also works at low
                frequencies where a 9 cm array barely sees any angle.  Strength grows with `zoom` (1x..4x).
    3. map    : SRP-PHAT direction-of-arrival estimate (`doa_state`) to CHECK the geometry.

Latency (what was wrong before): aplay was started with a 200 ms ring buffer that has to fill before it plays,
a 64 KiB pipe (= 2 s of audio) in front of it and a 300 ms frame queue.  Now every stage is bounded:
    FPGA->Pi read (2 ms) + DSP window (16 ms) + aplay ring (AUDIO_BUFFER_US) + small pipe (bounded) ~= 140-160 ms.
When something is too slow the OLD audio is dropped (a tiny click), it never piles up.

Usage:  python3 wysh_beamformer.py            (stand-alone, keyboard control)
        python3 wysh_av.py                    (with the camera, normal use)
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')       # tiny matrices: BLAS worker threads only burn CPU the camera needs

import sys
import time
import array
import fcntl
import termios
import threading
import subprocess
from collections import deque

import numpy as np
import serial

# =============================== CONFIG ===============================
SERIAL_PORT = '/dev/serial0'
SERIAL_BAUD = 3000000

SAMPLE_RATE = 27e6 / 26 / 64      # ~16226 Hz, fixed by the FPGA clock divider
ALSA_DEVICE = 'plughw:CARD=Headphones,DEV=0'

# --- output latency ------------------------------------------------------------------------
# aplay only starts playing when its ring buffer is FULL, so AUDIO_BUFFER_US *is* the output latency.
# If you hear crackling/underruns raise it (80000, 100000); if you want lower, try 40000.
AUDIO_BUFFER_US = 120000
AUDIO_PERIOD_US = 15000
PIPE_BYTES = 8192                 # kernel pipe in front of aplay (default 65536 = 2 s of audio!)
MAX_PIPE_BACKLOG = 2048           # bytes (~63 ms): if aplay is further behind than this we DROP, not queue
MAX_BUFFER_S = 0.08               # input queue cap (was 0.3 s)
READ_FRAMES = 32                  # serial read size in frames (~2 ms)

# --- 6-mic ring: ch0..ch5 = mics 0..5.  x = right, y = straight ahead (metres).
# Azimuth 0 = straight ahead, +90 = right, -90 = left.
# !! ASSUMPTIONS until checked on your board (use `wysh_av.py --tap` and the sound map):
RING_RADIUS_M = 0.046
RING_ANGLES_DEG = [0, 60, 120, 180, 240, 300]    # angle of ch0..ch5, 0 = top of board, clockwise

MIC_CHANNELS = [0, 1, 2, 3, 4, 5]
_ang = np.radians(RING_ANGLES_DEG)
MIC_POSITIONS = RING_RADIUS_M * np.stack([np.sin(_ang), np.cos(_ang)], axis=1)

AZIMUTH_SIGN = -1.0

# --- DSP ----------------------------------------------------------------------
NFFT = 256             # 63 Hz bins, 16 ms window
HOP = NFFT // 2
FREQ_MIN = 300.0
FREQ_MAX = 4000.0
HIGH_PASS_HZ = 100.0
ALPHA = 0.98           # covariance smoothing per frame (MVDR)
ENABLE_SOUND_MAP = True
MAP_INTERVAL = 1
OUTPUT_GAIN = 3.0
SPEED_OF_SOUND = 343.0

# --- audio ZOOM: values at zoom 1x  ->  zoom ZOOM_MAX ---------------------------
ZOOM_MAX = 4.0
SD_LOADING = (0.05, 0.008)     # super-directive diagonal loading: lower = sharper but more mic-noise/mismatch sensitive
MVDR_LOADING = (0.10, 0.03)    # adaptive MVDR loading (floor raised from 0.02: less self-cancellation)
MASK_REJECT_DEG = (110.0, 45.0)  # directions further than this from the look direction are rejected by the zoom filter
MASK_GAMMA = (1.0, 2.0)        # steepness of the zoom filter
MASK_FLOOR = (0.20, 0.03)      # minimum gain of rejected bins
MASK_C_OFF_CAP = 0.92          # keeps the per-frequency normalisation sane at very low frequencies
MASK_RELEASE = 0.75            # gain release per frame (higher = smoother / slower to close, fewer 'bubbles')
MAKEUP_DB_MAX = 5.0            # level make-up at max zoom (the filter also removes some of the target)
DOA_STEP_DEG = 5.0
DOA_SMOOTH = 0.9

# --- stream constants ----------------------------------------------------------
SYNC = 0xA5
N_STREAM_CH = 8
FRAME = 1 + 2 * N_STREAM_CH   # 17 bytes

MODES = ['omni', 'das', 'sd', 'mvdr']

# =============================== STATE ================================
running = True
azimuth = 0.0
mode = 'sd'            # 'omni' (everything) | 'das' | 'sd' | 'mvdr'
mask_on = True         # spatial (zoom) filter
zoom = 2.0
gain = OUTPUT_GAIN
stats = {'frames': 0, 'dropped': 0, 'resync': 0, 'skipped': 0, 'dsp_load': 0.0, 'q_ms': 0.0, 'pipe_ms': 0.0}
doa_state = {'az': None, 'p': None}      # sound map: array-frame azimuths and relative power


# ============================ FRAME PARSER ============================
def extract_frames(buf):
    """Pull complete, aligned frames out of bytearray `buf` (consumed in place).
    Returns int16 array (n, 8) or None."""
    while len(buf) >= 4 * FRAME and not (buf[0] == SYNC and buf[FRAME] == SYNC and
                                         buf[2 * FRAME] == SYNC and buf[3 * FRAME] == SYNC):
        stats['resync'] += 1
        nxt = buf.find(b'\xa5', 1)
        if nxt < 0:
            buf.clear()
        else:
            del buf[:nxt]
    if len(buf) < 4 * FRAME:
        return None
    n = len(buf) // FRAME
    raw = np.frombuffer(bytes(buf[:n * FRAME]), np.uint8).reshape(n, FRAME)
    bad = np.flatnonzero(raw[:, 0] != SYNC)
    if len(bad):
        n = int(bad[0])
        raw = raw[:n]
    if n == 0:
        return None
    pcm = np.ascontiguousarray(raw[:, 1:]).view('>i2').reshape(n, N_STREAM_CH)
    del buf[:n * FRAME]
    return pcm


# ============================ FRAME QUEUE =============================
class FrameQueue:
    def __init__(self, max_frames):
        self.q = deque()
        self.n = 0
        self.max = max_frames
        self.cv = threading.Condition()

    def put(self, arr):
        with self.cv:
            self.q.append(arr)
            self.n += len(arr)
            while self.n > self.max and len(self.q) > 1:     # too far behind: drop the OLDEST audio
                old = self.q.popleft()
                self.n -= len(old)
                stats['dropped'] += len(old)
            self.cv.notify()

    def get(self, timeout=0.2):
        with self.cv:
            if not self.q:
                self.cv.wait(timeout)
            if not self.q:
                return None
            arr = self.q.popleft()
            self.n -= len(arr)
            return arr


# ============================= AUDIO OUTPUT ===========================
class AudioOut:
    """aplay with a SMALL ring buffer and a SMALL pipe, so audio can never queue up behind the player."""

    def __init__(self, device=ALSA_DEVICE, rate=SAMPLE_RATE):
        self.p = subprocess.Popen(
            ['aplay', '-D', device, '-t', 'raw', '-f', 'S16_LE', '-r', str(int(round(rate))), '-c', '1',
             '-B', str(AUDIO_BUFFER_US), '-F', str(AUDIO_PERIOD_US)],
            stdin=subprocess.PIPE, bufsize=0)
        self.fd = self.p.stdin.fileno()
        try:
            fcntl.fcntl(self.fd, 1031, PIPE_BYTES)        # F_SETPIPE_SZ
        except OSError:
            pass
        self._n = array.array('i', [0])

    def backlog(self):
        try:
            fcntl.ioctl(self.fd, termios.FIONREAD, self._n, True)
            return self._n[0]
        except OSError:
            return 0

    def write(self, data):
        b = self.backlog()
        stats['pipe_ms'] = 1000.0 * b / (2 * SAMPLE_RATE)
        if b > MAX_PIPE_BACKLOG:                           # aplay is behind: skip instead of adding delay
            stats['skipped'] += len(data) // 2
            return
        mv = memoryview(data)
        while len(mv):
            mv = mv[os.write(self.fd, mv):]

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.terminate()
        except Exception:
            pass


def open_audio():
    return AudioOut()


# ============================= BEAMFORMER =============================
def _lerp(rng, t):
    return rng[0] + (rng[1] - rng[0]) * t


class Beamformer:
    def __init__(self, positions):
        self.pos = np.asarray(positions, dtype=float)
        self.M = len(self.pos)
        self.win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT))
        self.freqs = np.fft.rfftfreq(NFFT, 1.0 / SAMPLE_RATE)
        self.F = len(self.freqs)
        self.band = np.flatnonzero((self.freqs >= FREQ_MIN) & (self.freqs <= FREQ_MAX))
        self.nb = len(self.band)
        self.fb = self.freqs[self.band]
        self.hp = self.freqs < HIGH_PASS_HZ
        self.eye = np.eye(self.M)
        self.R = np.tile(self.eye * 1e-6, (self.nb, 1, 1)).astype(complex)      # covariance, band bins only
        self.ola = np.zeros(NFFT)
        self.g_prev = np.ones(self.F)
        self._az = None
        self._a = None
        self._beam_key = None
        # sound-map grid: conj steering vectors laid out (Fb, n_az, M) so the whole map is one batched matmul
        self.doa_az = np.arange(-180.0, 180.0, DOA_STEP_DEG)
        U = np.stack([np.sin(np.radians(self.doa_az)), np.cos(np.radians(self.doa_az))], axis=1)
        tau = U @ self.pos.T / SPEED_OF_SOUND                                   # (n_az, M)
        A = np.exp(1j * 2 * np.pi * self.fb[None, :, None] * tau[:, None, :])   # (n_az, Fb, M)
        self.A_T = np.ascontiguousarray(np.conj(A).transpose(1, 0, 2))          # (Fb, n_az, M)
        self.doa = np.zeros(len(self.doa_az))
        # diffuse-noise coherence of the array (3-D isotropic field) -> super-directive beamformer
        d = np.linalg.norm(self.pos[:, None, :] - self.pos[None, :, :], axis=2)
        self.gamma = np.sinc(2.0 * self.fb[:, None, None] * d[None] / SPEED_OF_SOUND)   # (Fb, M, M)

    # ---- geometry helpers ----
    def _steer(self, az_deg, freqs):
        r = np.radians(az_deg)
        u = np.array([np.sin(r), np.cos(r)])
        tau = self.pos @ u / SPEED_OF_SOUND
        return np.exp(1j * 2 * np.pi * freqs[:, None] * tau[None, :])

    def steering(self, az_deg):
        """a[f, m]: phase of a plane wave from azimuth az at mic m (mics nearer the source hear it earlier)."""
        if az_deg != self._az:
            self._a = self._steer(az_deg, self.freqs)
            self._az = az_deg
        return self._a

    def _prepare(self, az_deg, t):
        """Everything that only depends on (look direction, zoom): cached, recomputed when you click / zoom."""
        key = (round(float(az_deg), 2), round(float(t), 3))
        if key == self._beam_key:
            return
        a = self.steering(az_deg)
        ab = a[self.band]
        M = self.M
        # super-directive weights  w = G^-1 a / (a^H G^-1 a),  G = diffuse coherence + loading
        G = self.gamma + _lerp(SD_LOADING, t) * self.eye
        Ga = np.linalg.solve(G, ab[..., None])[..., 0]
        den = np.einsum('fm,fm->f', ab.conj(), Ga).real
        self.w_sd = Ga / den[:, None]
        # zoom filter normalisation: coherence a plane wave `reject` degrees away would produce, per frequency
        reject = _lerp(MASK_REJECT_DEG, t)
        c_off = np.zeros(self.nb)
        for sgn in (-1.0, 1.0):
            a2 = self._steer(az_deg + sgn * reject, self.fb)
            c_off = np.maximum(c_off, np.abs(np.einsum('fm,fm->f', ab.conj(), a2)) ** 2 / M ** 2)
        self.c_off = np.minimum(c_off, MASK_C_OFF_CAP)
        self._beam_key = key

    def process(self, frame, az_deg, mode, zoom=1.0, mask_on=True):
        """frame: (NFFT, M) float -> HOP output samples."""
        M = self.M
        b = self.band
        X = np.fft.rfft(frame * self.win[:, None], axis=0)                      # (F, M)
        Xb = X[b]
        self.R = ALPHA * self.R + (1 - ALPHA) * (Xb[:, :, None] * Xb[:, None, :].conj())

        mag = np.abs(Xb)
        Xn = Xb / (mag + 1e-12)                                                 # phase only

        # ---- sound map (SRP-PHAT), energy-gated so quiet noise bins do not vote ----
        tick = getattr(self, '_map_tick', 0)
        self._map_tick = (tick + 1) % MAP_INTERVAL
        if ENABLE_SOUND_MAP and tick == 0:
            E = (mag ** 2).sum(axis=1)
            wgt = E / (E + np.median(E) + 1e-12)
            s = np.matmul(self.A_T, Xn[:, :, None])[..., 0]                         # (Fb, n_az)
            p = ((s.real ** 2 + s.imag ** 2) * wgt[:, None]).sum(axis=0) / (wgt.sum() * M ** 2 + 1e-12)
            smooth = DOA_SMOOTH ** MAP_INTERVAL
            self.doa = smooth * self.doa + (1 - smooth) * p

        t = min(max((zoom - 1.0) / (ZOOM_MAX - 1.0), 0.0), 1.0)

        if mode == 'omni':
            Y = X.mean(axis=1)
        else:
            self._prepare(az_deg, t)
            a = self.steering(az_deg)
            ab = a[b]
            w = a / M                                                           # delay-and-sum
            if mode == 'sd':
                w = w.copy()
                w[b] = self.w_sd
            elif mode == 'mvdr' and M > 1 and self.nb:
                tr = np.trace(self.R, axis1=1, axis2=2).real / M
                Rb = self.R + (_lerp(MVDR_LOADING, t) * tr + 1e-10)[:, None, None] * self.eye
                Ria = np.linalg.solve(Rb, ab[..., None])[..., 0]
                den = np.einsum('fm,fm->f', ab.conj(), Ria).real
                w = w.copy()
                w[b] = Ria / den[:, None]
            Y = np.einsum('fm,fm->f', w.conj(), X)

            # ---- zoom filter: keep bins whose phase pattern matches the look direction ----
            if mask_on and self.nb >= 3:
                c = np.abs(np.einsum('fm,fm->f', ab.conj(), Xn)) ** 2 / M ** 2          # 0..1, per bin
                sc = np.clip((c - self.c_off) / (1.0 - self.c_off + 1e-6), 0.0, 1.0)    # 0 = like a rejected direction
                fl = _lerp(MASK_FLOOR, t)
                g = fl + (1.0 - fl) * sc ** _lerp(MASK_GAMMA, t)
                g = np.convolve(np.pad(g, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')
                gfull = np.full(self.F, g.mean())
                gfull[b] = g
                # fast attack, slow release: bins open at once, close gradually (less 'musical noise')
                gfull = np.where(gfull > self.g_prev, 0.5 * gfull + 0.5 * self.g_prev,
                                 MASK_RELEASE * self.g_prev + (1 - MASK_RELEASE) * gfull)
                self.g_prev = gfull
                Y = Y * gfull

        Y[self.hp] = 0.0
        if mode != 'omni' and mask_on:
            Y = Y * 10 ** (MAKEUP_DB_MAX * t / 20.0)
        y = np.fft.irfft(Y, NFFT) * self.win
        self.ola += y
        out = self.ola[:HOP].copy()
        self.ola = np.concatenate([self.ola[HOP:], np.zeros(HOP)])
        return out


# ================================ THREADS =============================
def reader_loop(ser, fq):
    buf = bytearray()
    chunk = FRAME * READ_FRAMES
    while running:
        try:
            data = ser.read(max(chunk, ser.in_waiting))     # blocks ~2 ms for a full chunk instead of spinning on 1-byte reads
        except Exception as e:
            print(f"\nserial error: {e}")
            time.sleep(0.5)
            continue
        if not data:
            continue
        buf += data
        pcm = extract_frames(buf)
        if pcm is None:
            continue
        sel = pcm[:, MIC_CHANNELS].astype(np.float64) / 32768.0
        stats['frames'] += len(sel)
        fq.put(sel)


def dsp_loop(fq, player):
    global running
    bfo = Beamformer(MIC_POSITIONS)
    in_buf = np.zeros((0, bfo.M))
    doa_state['az'] = bfo.doa_az
    while running:
        arr = fq.get()
        if arr is None:
            continue
        stats['q_ms'] = 1000.0 * fq.n / SAMPLE_RATE
        in_buf = np.concatenate([in_buf, arr])
        outs = []
        t0 = time.perf_counter()
        while len(in_buf) >= NFFT:
            outs.append(bfo.process(in_buf[:NFFT], AZIMUTH_SIGN * azimuth, mode, zoom, mask_on))
            in_buf = in_buf[HOP:]
        if outs:
            dt = time.perf_counter() - t0
            stats['dsp_load'] = 0.9 * stats['dsp_load'] + 0.1 * (dt / (len(outs) * HOP / SAMPLE_RATE))
            doa_state['p'] = bfo.doa
            y = np.clip(np.concatenate(outs) * gain, -1.0, 1.0)
            try:
                player.write((y * 32767).astype('<i2').tobytes())
            except (BrokenPipeError, ValueError, OSError):
                print("\naplay closed - stopping (check ALSA_DEVICE / `aplay -l`)")
                running = False


def stats_loop():
    last_t, last_n = time.time(), 0
    while running:
        time.sleep(5.0)
        now = time.time()
        n = stats['frames']
        print(f"[stats] {(n - last_n) / (now - last_t):7.0f} fr/s | DSP {stats['dsp_load'] * 100:3.0f}% of real time | "
              f"queue {stats['q_ms']:3.0f} ms | pipe {stats['pipe_ms']:3.0f} ms | dropped {stats['dropped']} "
              f"skipped {stats['skipped']} resync {stats['resync']} | az {azimuth:+.0f} | {mode} | "
              f"zoom {zoom:.1f}x | filter {'on' if mask_on else 'off'} | gain {gain:g}")
        last_t, last_n = now, n


# ================================ MAIN ================================
def main():
    global ENABLE_SOUND_MAP
    ENABLE_SOUND_MAP = False  # Only the AV viewer consumes the map.
    global running, azimuth, mode, gain, zoom, mask_on
    port = sys.argv[1] if len(sys.argv) > 1 else SERIAL_PORT
    print("WYSH beamformer (stand-alone)")
    print("  <number> steer (deg) | m cycle omni/das/sd/mvdr | z <x> zoom 1..4 | f filter on/off | g <x> gain | q quit")
    try:
        ser = serial.Serial(port, SERIAL_BAUD, timeout=0.1)
        ser.reset_input_buffer()
    except Exception as e:
        print(f"Cannot open {port}: {e}")
        sys.exit(1)
    player = open_audio()
    fq = FrameQueue(int(MAX_BUFFER_S * SAMPLE_RATE))
    for fn, args in ((reader_loop, (ser, fq)), (dsp_loop, (fq, player)), (stats_loop, ())):
        threading.Thread(target=fn, args=args, daemon=True).start()
    while running:
        try:
            cmd = input("beam> ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            break
        if cmd == 'q':
            break
        elif cmd == 'm':
            mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
            print("mode:", mode)
        elif cmd == 'f':
            mask_on = not mask_on
            print("zoom filter:", mask_on)
        elif cmd[:1] in 'gz' and cmd[1:].strip():
            try:
                v = float(cmd[1:])
                if cmd[0] == 'g':
                    gain = v
                else:
                    zoom = min(max(v, 1.0), ZOOM_MAX)
            except ValueError:
                print("usage: g 5 | z 2")
        elif cmd:
            try:
                azimuth = float(cmd)
            except ValueError:
                print("unknown command")
    running = False
    player.close()
    ser.close()


if __name__ == '__main__':
    main()
