#!/usr/bin/env python3
"""
WYSH - What You See Is What You Hear      (audio + video, with audio-visual ZOOM)

Runs on the Raspberry Pi.
    mic array -> FPGA -> UART -> beamformer + zoom filter -> headphones
    phone / Pi camera -> live video in your PC browser  (http://<pi-ip>:8000)

In the browser:
    click           : steer the beam to that point
    mouse wheel     : ZOOM in/out toward the cursor.  The picture zooms AND the audio zooms
                      (stricter direction filter, sharper beam) around that point.
    Audio focus     : slider = minimum audio zoom even when the picture is not zoomed (default 2x)
    orange curve    : SOUND MAP - where sound is coming from, drawn on the video
    Align button    : click the person who is talking, then press Align -> fixes constant offsets

Audio modes
    Super-directive : default. Fixed beam, robust to small errors in the mic geometry.
    MVDR            : adaptive, strongest on ONE interferer, but it cancels the talker if the geometry is off.
    Delay-and-sum   : plain, very wide on a 9 cm array.  Everything : no beam.

Usage
    python3 wysh_av.py            # run everything
    python3 wysh_av.py --upright  # vertical board, people at mic height
    python3 wysh_av.py --upright --hfov 40  # measured portrait horizontal field of view
    python3 wysh_av.py --pi-video # process video on Pi if phone is inaccessible to browser
    python3 wysh_av.py --tap      # tap test: which channel hears which mic
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')       # must be set BEFORE numpy is imported

import sys
import time
import threading

sys.setswitchinterval(0.001)             # the UART reader thread must get the GIL back within ~1 ms, not 5 ms

import numpy as np
import cv2
import serial

import wysh_beamformer as bf
import wysh_camera_view as cam

AV_AZIMUTH_OFFSET_DEG = 0.0          # camera-vs-array rotation; the Align button sets this for you
AUDIO_FOCUS_DEFAULT = 2.0            # minimum audio zoom (1..4) even when the picture is not zoomed
state = {'offset': AV_AZIMUTH_OFFSET_DEG, 'focus': AUDIO_FOCUS_DEFAULT}
cam.ZOOM_MAX = bf.ZOOM_MAX


# ----------------------------- tap test --------------------------------
def tap_test(port):
    chans = [0, 1, 2, 3, 4, 5, 7]
    ser = serial.Serial(port, bf.SERIAL_BAUD, timeout=0.1)
    ser.reset_input_buffer()
    buf, acc, last = bytearray(), [], time.time()
    print("Tap or rub ONE mic at a time with a fingertip. Ctrl+C to stop.\n")
    try:
        while True:
            buf += ser.read(max(1, ser.in_waiting))
            pcm = bf.extract_frames(buf)
            if pcm is not None:
                acc.append(pcm[:, chans].astype(float))
            if time.time() - last >= 0.3 and acc:
                d = np.vstack(acc)
                acc = []
                rms = np.sqrt(((d - d.mean(axis=0)) ** 2).mean(axis=0))
                top = int(np.argmax(rms))
                mark = f"  <-- ch{chans[top]}" if rms[top] > 3 * np.median(rms) else ""
                print("  ".join(f"ch{c}:{int(r):5d}" for c, r in zip(chans, rms)) + mark)
                last = time.time()
    except KeyboardInterrupt:
        pass


# ------------------------- video -> audio links ------------------------
def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def steer(az_cam):
    bf.azimuth = wrap180(az_cam + state['offset'])
    print(f"beam -> {bf.azimuth:+.1f} deg | zoom {bf.zoom:.1f}x | {bf.mode}")


def set_zoom(z):
    bf.zoom = min(max(z, state['focus']), bf.ZOOM_MAX)


def sound_peak():
    """(azimuth in CAMERA frame of the strongest sound, array-frame azimuth, is_clear)"""
    p, azg = bf.doa_state.get('p'), bf.doa_state.get('az')
    if p is None or azg is None or p.max() <= 0:
        return None, None, False
    k = int(np.argmax(p))
    theta = float(azg[k])
    return wrap180(bf.AZIMUTH_SIGN * theta - state['offset']), theta, bool(p.max() > 1.25 * np.median(p))


def draw_sound_map(img):
    """orange curve along the bottom of the video: how much sound comes from each direction"""
    p, azg = bf.doa_state.get('p'), bf.doa_state.get('az')
    if p is None or azg is None:
        return
    h, w = img.shape[:2]
    pn = (p - p.min()) / (p.max() - p.min() + 1e-12)
    xs = np.arange(0, w, 6)
    az_cam = np.array([cam.view_x_to_az(x / w) for x in xs])
    th = wrap180(bf.AZIMUTH_SIGN * (az_cam + state['offset']))
    vals = np.interp(th, azg, pn, period=360.0)
    pts = np.array([(int(x), int(h - 40 - v * 90)) for x, v in zip(xs, vals)], np.int32)
    cv2.polylines(img, [pts], False, (0, 170, 255), 3, cv2.LINE_AA)
    peak, _, clear = sound_peak()
    if peak is not None and clear:
        xp = int(cam.az_to_view_x(peak) * w)
        if 0 <= xp < w:
            cv2.circle(img, (xp, h - 40 - 95), 9, (0, 170, 255), -1, cv2.LINE_AA)
            cv2.putText(img, f"sound {peak:+.0f}", (max(xp - 40, 0), h - 40 - 112),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 170, 255), 2, cv2.LINE_AA)


def route_status(q):
    peak, theta, clear = sound_peak()
    power = bf.doa_state.get('p')
    curve = []
    if power is not None:
        norm = (power - power.min()) / (np.ptp(power) + 1e-12)
        angles = [cam.view_x_to_az(i / 100) for i in range(101)]
        th = bf.AZIMUTH_SIGN * (np.asarray(angles) + state['offset'])
        curve = np.interp(th, bf.doa_state['az'], norm, period=360).round(3).tolist()
    half = cam.CAMERA_HFOV_DEG / 2
    edge = int(half // cam.GRID_STEP_DEG) * cam.GRID_STEP_DEG
    return {'grid': [(a, cam.az_to_view_x(a)) for a in range(-edge, edge+1, cam.GRID_STEP_DEG)],
            'target': None if cam.selected_az is None else cam.az_to_view_x(cam.selected_az),
            'peak_x': cam.az_to_view_x(peak) if clear and abs(peak) <= half else None,
            'curve': curve, 'left': cam._x0(), 'scale': cam.view_zoom,
            'az': bf.azimuth, 'mode': bf.mode, 'gain': bf.gain, 'zoom': bf.zoom, 'mask': bf.mask_on,
            'offset': state['offset'], 'focus': state['focus'], 'peak': peak, 'peak_clear': clear,
            'frames': bf.stats['frames'], 'dropped': bf.stats['dropped'], 'resync': bf.stats['resync'],
            'skipped': bf.stats['skipped'], 'dsp': bf.stats['dsp_load'] * 100.0,
            'q_ms': bf.stats['q_ms'], 'pipe_ms': bf.stats['pipe_ms'],
            'fps': cam.fps, 'enc': cam.enc_ms}


def route_set(q):
    if 'mode' in q and q['mode'][0] in bf.MODES:
        bf.mode = q['mode'][0]
    if 'mask' in q:
        bf.mask_on = q['mask'][0] == '1'
    if 'gain' in q:
        try:
            bf.gain = min(max(float(q['gain'][0]), 0.0), 50.0)
        except ValueError:
            pass
    if 'focus' in q:
        try:
            state['focus'] = min(max(float(q['focus'][0]), 1.0), bf.ZOOM_MAX)
            set_zoom(cam.view_zoom)
        except ValueError:
            pass
    return route_status(q)


def route_align(q):
    """Click the talker first. Sets the offset so that the strongest sound lines up with that click."""
    if cam.selected_az is None:
        return dict(route_status(q), msg='Click on the person who is talking first, then press Align.')
    peak, theta, clear = sound_peak()
    if theta is None or not clear:
        return dict(route_status(q), msg='No clear sound source yet - keep talking and try again.')
    state['offset'] = wrap180(bf.AZIMUTH_SIGN * theta - cam.selected_az)
    steer(cam.selected_az)
    return dict(route_status(q), msg=f'Aligned: offset {state["offset"]:+.1f} deg')


AV_PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>WYSH</title>
<style>button{font-size:15px;padding:6px 10px;margin:2px}</style></head>
<body style="margin:0;background:#111;color:#eee;font-family:sans-serif">
<img id="v" src="/stream" style="width:100%;max-width:1280px;display:block;cursor:crosshair">
<div style="padding:10px;font-size:16px;max-width:1280px">
  <div id="info">Click = steer the beam. Mouse wheel = ZOOM video + audio toward the cursor.</div>
  <div style="margin-top:8px">
    Zoom: <button onclick="zoomBtn(1)">+</button><button onclick="zoomBtn(-1)">-</button><button onclick="fetch('/zoom?reset=1').then(refresh)">Reset</button>
    &nbsp; Audio:
    <button onclick="setp('mode=omni')">Everything (no beam)</button>
    <button onclick="setp('mode=das')">Delay-and-sum</button>
    <button onclick="setp('mode=sd')">Super-directive</button>
    <button onclick="setp('mode=mvdr')">MVDR</button>
    <button onclick="setp('mask=1')">Zoom filter ON</button>
    <button onclick="setp('mask=0')">OFF</button>
  </div>
  <div style="margin-top:6px">Gain <input type="range" min="0" max="20" step="0.5" value="3" oninput="setp('gain='+this.value)">
    &nbsp; Audio focus (min zoom) <input type="range" min="1" max="4" step="0.1" value="2" oninput="setp('focus='+this.value)">
    &nbsp; <button onclick="align()">Align mics with video (click the talker first)</button></div>
  <div id="st" style="margin-top:8px;opacity:.85"></div>
  <div id="st2" style="margin-top:4px;opacity:.65;font-size:14px"></div>
</div>
<script>
const v=document.getElementById('v'), info=document.getElementById('info'), st=document.getElementById('st'), st2=document.getElementById('st2');
function show(j){ st.textContent='beam '+j.az.toFixed(1)+' deg | zoom '+j.zoom.toFixed(1)+'x | '+j.mode+' | filter '+(j.mask?'on':'off')
  +' | gain '+j.gain+' | offset '+j.offset.toFixed(1)+' | loudest sound '+(j.peak===null?'-':(j.peak_clear?j.peak.toFixed(0)+' deg':'unclear'));
  st2.textContent='DSP '+j.dsp.toFixed(0)+'% | audio queue '+j.q_ms.toFixed(0)+' ms + pipe '+j.pipe_ms.toFixed(0)+' ms | dropped '+j.dropped
  +' skipped '+j.skipped+' resync '+j.resync+' | video '+j.fps.toFixed(0)+' fps, encode '+j.enc.toFixed(0)+' ms'; }
async function refresh(){ try{ show(await (await fetch('/status')).json()); }catch(e){} }
async function setp(q){ show(await (await fetch('/set?'+q)).json()); }
async function align(){ const j=await (await fetch('/align')).json(); show(j); if(j.msg) info.textContent=j.msg; }
async function zoomAt(dir,x){ const j=await (await fetch('/zoom?dir='+dir+'&x='+x)).json();
  info.textContent='zoom '+j.zoom.toFixed(1)+'x, beam '+j.az.toFixed(1)+' deg'; refresh(); }
function zoomBtn(d){ zoomAt(d,0.5); }
v.addEventListener('click', async e=>{
  const r=v.getBoundingClientRect(); const x=(e.clientX-r.left)/r.width;
  const j=await (await fetch('/click?x='+x)).json(); info.textContent='steering to '+j.az.toFixed(1)+' deg'; refresh(); });
v.addEventListener('wheel', e=>{ e.preventDefault(); const r=v.getBoundingClientRect();
  zoomAt(e.deltaY<0?1:-1,(e.clientX-r.left)/r.width); }, {passive:false});
async function poll(){ await refresh(); setTimeout(poll,document.hidden?1500:180); }
poll();
</script></body></html>"""


DIRECT_VIEW = b"""<style>
body{width:min(100%,1280px,max(860px,134vh));margin:auto!important;background:#0c1015!important;color:#edf2f6!important;font:14px system-ui!important}
#stage{position:relative;overflow:hidden;width:100%;aspect-ratio:16/9;background:#151a21}
#deck{padding:12px 16px 16px!important;background:#151a21;font:14px system-ui!important}
#deck>div:nth-child(2),#deck>div:nth-child(3),#infoRow{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
#infoRow{justify-content:space-between;color:#bdc7d1;font-size:13px}
#deck button,#rotation{background:#222b36;border:1px solid #394653;color:#f3f6fa;cursor:pointer;border-radius:7px;margin:0;font:500 13px system-ui;min-height:32px;min-width:32px;padding:5px 11px}
#deck button:hover,#rotation:hover{background:#34454e}
#deck button[aria-pressed=true]{background:#92e9cf;color:#09241d}
#deck input{accent-color:#92e9cf;width:clamp(85px,10vw,145px)}
#st,#st2{font:12px system-ui!important;font-variant-numeric:tabular-nums!important}
#angles{display:flex;align-items:center;gap:8px}
#sensor{color:#92e9cf}
</style><div id="stage">
<img id="phone" alt="Waiting for phone camera" style="position:absolute;top:0;left:0;transform-origin:0 0;visibility:hidden">
<canvas id="v" style="position:absolute;inset:0;width:100%;height:100%;cursor:crosshair"></canvas>
</div><div id="warning" style="padding-left:10px;color:#ffc664"></div>"""

DIRECT_JS = b"""
const phone=document.getElementById('phone'), warn=document.getElementById('warning');
const cameraURL='__PHONE_URL__';
let retry;
phone.onerror=()=>{warn.textContent='Camera unavailable. Start IP Webcam or check '+cameraURL;
  clearTimeout(retry); retry=setTimeout(()=>{phone.src=cameraURL},3000)};
phone.onload=()=>{warn.textContent='';clearTimeout(retry)};
phone.src=cameraURL;
const deck=info.parentElement; deck.id='deck';
const row=document.createElement('div');row.id='infoRow';deck.prepend(row);row.append(info);
row.insertAdjacentHTML('beforeend','<label id="angles"><span id="sensor"></span> Phone <select id="rotation"><option value="auto">Auto</option><option value="90">Portrait</option><option value="0">Landscape</option><option value="180">Landscape flipped</option><option value="270">Portrait flipped</option></select></label>');
const rotation=document.getElementById('rotation'), sensor=document.getElementById('sensor');
let latest=null, detected=90, sensing=false, pending=null, repeats=0;
try{rotation.value=localStorage.getItem('wyshPhone')||'auto'}catch(e){}
function angle(){return rotation.value==='auto'?detected:Number(rotation.value)}
function fromGravity(x,y){
 if(Math.max(Math.abs(x),Math.abs(y))<4 || Math.abs(Math.abs(x)-Math.abs(y))<1.5)return null;
 return Math.abs(y)>Math.abs(x)?(y>0?90:270):(x>0?0:180);
}
async function watchPhone(){
 if(rotation.value==='auto'&&!document.hidden){
  try{
   const response=await fetch(new URL('/sensors.json?sense=gravity,accel',cameraURL),{cache:'no-store',signal:AbortSignal.timeout(2300)});
   const data=await response.json();
   const rows=data.gravity?.data?.length?data.gravity.data:data.accel?.data;
   const xy=rows?.[rows.length-1]?.[1];
   sensing=!!xy && Number.isFinite(xy[0]) && Number.isFinite(xy[1]);
   if(sensing){
    const a=fromGravity(xy[0],xy[1]);
    repeats=(a===pending)?repeats+1:1;pending=a;
    if(a!==null&&repeats>=2)detected=a;
   }
  }catch(e){sensing=false}
 }
 setTimeout(watchPhone,sensing?500:2500);
}
watchPhone();
rotation.onchange=()=>{try{localStorage.setItem('wyshPhone',rotation.value)}catch(e){} if(latest)overlay(latest)};
window.addEventListener('resize',()=>{if(latest)overlay(latest)});
function shape(w,h){
 const a=angle(),turn=a%180!==0;
 const raw=phone.naturalWidth&&phone.naturalHeight?phone.naturalWidth/phone.naturalHeight:16/9;
 const ratio=turn?1/raw:raw;
 const W=Math.max(w,h*ratio),H=W/ratio;
 return {a,turn,W,H,pad:(W-w)/2};
}
function clickFraction(e,r){
 return .5+(e.clientX-r.left-r.width/2)/shape(r.width,r.height).W;
}
function overlay(j){
 latest=j;
 sensor.textContent=rotation.value==='auto'?(sensing?(angle()%180?'Portrait':'Landscape'):'Sensor off - select orientation'):'';
 const buttons=deck.querySelectorAll('button');
 ['omni','das','sd','mvdr'].forEach((m,i)=>buttons[3+i].setAttribute('aria-pressed',String(j.mode===m)));
 buttons[7].setAttribute('aria-pressed',String(j.mask));
 buttons[8].setAttribute('aria-pressed',String(!j.mask));
 const w=v.width=Math.max(1,v.clientWidth), h=v.height=Math.max(1,v.clientHeight);
 const c=v.getContext('2d'), z=j.scale;
 const {a,turn,W,H,pad}=shape(w,h),bottom=h;
 const tx=-W*z*j.left-pad,ty=(h-z*H)/2;
 const matrix={0:[z,0,0,z,tx,ty],90:[0,z,-z,0,tx+W*z,ty],
  180:[-z,0,0,-z,tx+W*z,ty+H*z],270:[0,-z,z,0,tx,ty+H*z]}[a];
 phone.style.width=(turn?H:W)+'px';phone.style.height=(turn?W:H)+'px';
 phone.style.transform='matrix('+matrix.join(',')+')';
 const px=x=>x*W-pad;
 phone.style.visibility='visible';
 c.font='bold 14px sans-serif'; c.shadowColor='#000'; c.shadowBlur=3;
 function line(x,col,width){if(x<0||x>1)return;
   c.strokeStyle=col;c.lineWidth=width;c.beginPath();c.moveTo(px(x),0);c.lineTo(px(x),h);c.stroke()}
 for(const [a,x] of j.grid){
   if(px(x)<0||px(x)>w)continue;
   c.fillStyle=a?'white':'yellow';line(x,a?'#ffffff66':'yellow',a?1:2);
   c.fillText((a>0?'+':'')+a,Math.min(w-24,px(x)+3),21)}
 if(j.target!==null)line(j.target,'#ff4040',3);
 c.strokeStyle=c.fillStyle='orange';c.lineWidth=3;c.beginPath();
 j.curve.forEach((p,i)=>c.lineTo(px(i/100),bottom-30-p*Math.min(90,h*.28)));c.stroke();
 if(j.peak_x!==null){c.beginPath();c.arc(px(j.peak_x),bottom-38-Math.min(90,h*.28),6,0,7);c.fill()}
 c.fillStyle='white';c.fillText('Video '+z.toFixed(1)+'x   Beam '+j.az.toFixed(1)+' deg',10,bottom-9);
}
"""

def direct_server():
    import json
    start = AV_PAGE.index(b'<img ')
    end = AV_PAGE.index(b'>', start) + 1
    page = AV_PAGE[:start] + DIRECT_VIEW + AV_PAGE[end:]
    page = page.replace(b'(e.clientX-r.left)/r.width', b'clickFraction(e,r)')
    page = page.replace(b'<head>', b'<head><meta name="viewport" content="width=device-width, initial-scale=1">')
    url = json.dumps(cam.CAMERA_SOURCE).replace('<', '%3C').encode()
    script = DIRECT_JS.replace(b"'__PHONE_URL__'", url)
    page = page.replace(b'function show(j){', script + b'function show(j){ overlay(j);')
    start = page.index(b"+' | video '")
    end = page.index(b'; }', start)
    cam.PAGE = page[:start] + b" +' | video direct from phone'" + page[end:]
    with cam.ThreadingHTTPServer(('0.0.0.0', cam.HTTP_PORT), cam.Handler) as srv:
        print(f"Open http://wyshpi.local:{cam.HTTP_PORT} in your laptop browser")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


class UprightBeamformer(bf.Beamformer):
    """Horizontal scan across the front of a vertical array at source height."""
    def __init__(self, positions):
        super().__init__(positions)  # keep actual pair distances for diffuse noise
        self.doa_az = np.arange(-90., 90.01, bf.DOA_STEP_DEG)
        delays = np.sin(np.radians(self.doa_az))[:, None] * self.pos[None, :, 0] / bf.SPEED_OF_SOUND
        self.A_T = np.ascontiguousarray(np.exp(
            -2j * np.pi * self.fb[:, None, None] * delays[None, :, :]))
        self.doa = np.zeros(len(self.doa_az))

    def _steer(self, az_deg, freqs):
        delays = self.pos[:, 0] * np.sin(np.radians(az_deg)) / bf.SPEED_OF_SOUND
        return np.exp(2j * np.pi * freqs[:, None] * delays[None, :])


# --------------------------------- main --------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="WYSH wide viewer")
    parser.add_argument('--upright', action='store_true', help='Vertical mic board facing the talkers')
    parser.add_argument('--hfov', type=float, help='Measured horizontal view in portrait degrees')
    parser.add_argument('--tap', action='store_true')
    parser.add_argument('--pi-video', action='store_true', help='Legacy unrotated Pi video path')
    parser.add_argument('port', nargs='?', default=bf.SERIAL_PORT)
    opts = parser.parse_args()
    if opts.upright:
        bf.Beamformer = UprightBeamformer
    if opts.hfov is not None:
        if not 0 < opts.hfov < 180:
            parser.error('HFOV must be between 0 and 180 degrees')
        cam.CAMERA_HFOV_DEG = opts.hfov
    direct = (str(cam.CAMERA_SOURCE).startswith(('http://','https://'))
              and cam.urlparse(cam.CAMERA_SOURCE).hostname not in ('localhost','127.0.0.1')
              and not cam.CAMERA_ROTATE_180 and not opts.pi_video)
    bf.MAP_INTERVAL = 8
    port = opts.port
    if opts.tap:
        tap_test(port)
        return

    try:
        ser = serial.Serial(port, bf.SERIAL_BAUD, timeout=0.1)
        ser.reset_input_buffer()
    except Exception as e:
        print(f"Cannot open {port}: {e}")
        sys.exit(1)

    bf.AUDIO_BUFFER_US = 180000  # AV only: tolerate short scheduling stalls
    bf.MAX_BUFFER_S = 0.24
    bf.MAX_PIPE_BACKLOG = 4096
    player = bf.open_audio()

    bf.mode = 'sd'                       # robust super-directive beam; try MVDR once the sound map matches the video
    bf.zoom = state['focus']
    fq = bf.FrameQueue(int(bf.MAX_BUFFER_S * bf.SAMPLE_RATE))
    for fn, a in ((bf.reader_loop, (ser, fq)), (bf.dsp_loop, (fq, player)), (bf.stats_loop, ())):
        threading.Thread(target=fn, args=a, daemon=True).start()

    cam.click_callback = steer
    cam.zoom_callback = set_zoom
    cam.overlay_hook = draw_sound_map
    cam.extra_routes = {'/status': route_status, '/set': route_set, '/align': route_align}
    cam.PAGE = AV_PAGE

    print(f"audio: {port} -> beamformer ({len(bf.MIC_CHANNELS)} mics) -> {bf.ALSA_DEVICE}")
    print(f"video: {cam.CAMERA_SOURCE}   HFOV {cam.CAMERA_HFOV_DEG:g} deg")
    try:
        direct_server() if direct else cam.main()
    finally:
        bf.running = False
        player.close()
        ser.close()
        print("done")


if __name__ == '__main__':
    main()
