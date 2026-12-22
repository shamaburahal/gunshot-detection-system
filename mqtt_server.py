"""
mqtt_server.py
Central server: event grouping, audio fetch from all nodes, cross-correlation
TDOA, ML classification, clock-sync calibration, dashboard forwarding.

Flow:
  1. A node hears a loud impulse and publishes gunshot/detections/<id>.
  2. The server opens an event and asks ALL online nodes for the same
     0.6 s window of audio (gunshot/cmd/fetch). Every node keeps the last
     few seconds in memory, so nodes that did not trigger still answer.
  3. The clips (gunshot/clip/<id>) carry the exact GPS/PPS time of their
     first sample. The server aligns them by cross-correlation (GCC-PHAT),
     which measures arrival-time differences far more precisely than the
     nodes' own trigger times.
  4. The ML model checks the detecting nodes' audio.
  5. 3+ nodes with a clear correlation -> TDOA position -> dashboard.

Sync calibration: publish gunshot/cmd/calibrate {"arm": true} (dashboard
"Sync clocks" button), then clap once in the middle of the node layout.
The measured per-node offsets are saved and removed from later events.

Run:
    python mqtt_server.py
"""

import itertools
import json
import math
import os
import struct
import threading
import time
from datetime import datetime

import numpy as np
import paho.mqtt.client as mqtt
from scipy.optimize import least_squares

import event_db
import mqtt_config as cfg
import node_layout

try:
    import requests
    HAVE_REQUESTS = True
except ImportError:
    HAVE_REQUESTS = False

# ── ML classifier ─────────────────────────────────────────────────────────────
GUNSHOT_MIN_CONFIDENCE = 0.01   # very low for TDOA testing — raise to 0.80 for real deployment

try:
    import joblib
    import librosa
    from features import extract_features

    _model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
    _model = joblib.load(_model_path)
    print(f"[ML] Model loaded: {_model_path}")
    ML_AVAILABLE = True
except Exception as e:
    _model = None
    ML_AVAILABLE = False
    print(f"[ML] WARNING: Could not load ML model ({e})")
    print("[ML] All detections will pass through unclassified.")


def classify_samples(samples: np.ndarray, fs: float) -> float:
    """Gunshot probability 0-1 for int16 samples. 1.0 if no model (fail-open)."""
    if not ML_AVAILABLE:
        return 1.0
    audio = samples.astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 1e-6:
        audio = audio / peak
    audio = librosa.resample(audio, orig_sr=int(round(fs)), target_sr=22050)
    min_samples = int(22050 * 0.1)
    if len(audio) < min_samples:
        audio = np.pad(audio, (0, min_samples - len(audio)))
    feats = extract_features(audio, sr=22050).reshape(1, -1)
    return float(_model.predict_proba(feats)[0][1])


# ── Settings ──────────────────────────────────────────────────────────────────
SPEED_OF_SOUND  = 343.0
FS_NOMINAL      = 16000
FETCH_PRE_SEC   = 0.25     # clip starts this long before the first detection
FETCH_LEN_SEC   = 0.60     # clip length (must fit the nodes' ring buffer)
EVENT_MERGE_SEC = 0.5      # detections this close belong to one event
CLIP_WAIT_SEC   = 3.5      # give up waiting for missing clips after this
ONLINE_SEC      = 5.0      # node counts as online if heard this recently
MIN_CORR        = 0.30     # minimum correlation to trust a node's delay
CALIB_ARM_SEC   = 120.0    # sync mode stays armed this long
ML_LEN          = 8000     # samples given to the classifier (0.5 s)
CLIP_HDR        = struct.Struct("<4sIdfI")   # magic, id, start_epoch, fs, count

_client = None
_lock = threading.Lock()
_events = []                  # open events, see on_detection()
_req_ids = itertools.count(int(time.time()) % 100000 * 10)
_last_seen = {}               # node_id -> time.time() of last heartbeat
_node_gps = {}                # node_id -> (lat, lon) from heartbeats
_calib_armed_until = 0.0


# ── Coordinates ───────────────────────────────────────────────────────────────

def gps_to_xy(lat, lon, origin_lat, origin_lon):
    R = 6_371_000.0
    x = R * math.radians(lon - origin_lon) * math.cos(math.radians(origin_lat))
    y = R * math.radians(lat - origin_lat)
    return x, y


def xy_to_gps(x, y, origin_lat, origin_lon):
    R = 6_371_000.0
    lat = origin_lat + math.degrees(y / R)
    lon = origin_lon + math.degrees(x / (R * math.cos(math.radians(origin_lat))))
    return float(lat), float(lon)


def node_position(node_id, fallback=None):
    """Calibrated position if available, else the node's own GPS."""
    return node_layout.position(node_id) or _node_gps.get(node_id) or fallback


# ── Dashboard ─────────────────────────────────────────────────────────────────
DASH_BASE = cfg.DASHBOARD_URL.rsplit("/", 1)[0]


def _post(path, **kw):
    if not HAVE_REQUESTS:
        return
    try:
        requests.post(DASH_BASE + path, timeout=2, **kw)
    except Exception as e:
        print(f"[dashboard] not reachable: {e}")


def save_to_db(clips, **fields):
    """Permanent record of the event and its audio. A storage problem (full or
    damaged SD card) must never stop detection, so errors are only printed."""
    try:
        event_id = event_db.save_event(**fields)
        print(f"[DB] saved as event {event_id} ({fields['kind']})")
    except Exception as e:
        print(f"[DB] WARNING: event not saved: {e}")
        return
    try:
        event_db.save_clips(event_id, clips)
    except Exception as e:
        print(f"[DB] WARNING: audio of event {event_id} not saved: {e}")


def forward_to_dashboard(node_id, lat, lon, num_nodes, **extra):
    """Send the event to the map. Returns what was sent."""
    # Offset from the anchor node (node_0) in meters east/north, so the map
    # can keep the pin locked to node_0 when node_0's GPS position moves.
    anchor_id = node_layout._layout.get("anchor_node", "node_0")
    a = node_position(anchor_id)
    if a:
        e, n = gps_to_xy(lat, lon, a[0], a[1])
        extra.update(anchor=anchor_id, rel_e=round(e, 3), rel_n=round(n, 3))
    data = dict({"node_id": node_id, "lat": round(lat, 7),
                 "lon": round(lon, 7), "num_nodes": num_nodes}, **extra)
    _post("/event", json=data)
    return data


def show_and_save(kind, clips, record, node_id, lat, lon, num_nodes, **extra):
    """Map first (no added delay), then the permanent record with the same values."""
    now = time.time()
    sent = forward_to_dashboard(node_id, lat, lon, num_nodes, timestamp=datetime.fromtimestamp(now)
                                .strftime("%Y-%m-%d %H:%M:%S"), **extra)
    keep = ("lat", "lon", "num_nodes", "anchor", "rel_e", "rel_n", "nodes_used", "fit_error_m")
    save_to_db(clips, kind=kind, saved_at=now, source=node_id,
               **{k: sent[k] for k in keep if k in sent}, **record)


# ── Cross-correlation ─────────────────────────────────────────────────────────

def _band_weights(nfft, fs, lo=250.0, hi=6000.0):
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    return ((f >= lo) & (f <= hi)).astype(float)


def measure_delay(ref, ref_start, ref_fs, seg_a, seg_b, other, other_start, other_fs, max_lag):
    """
    Arrival time of the sound in `other` minus its arrival in `ref`, seconds.
    ref[seg_a:seg_b] is the reference segment around the sound.
    Returns (delay, correlation) or None.
    """
    x = ref[seg_a:seg_b].astype(float)
    x -= x.mean()
    t_x = ref_start + seg_a / ref_fs                       # time of x[0]

    k0 = (t_x - other_start) * other_fs                    # where x[0] sits in `other`
    L = int(math.ceil(max_lag * other_fs)) + 2
    lo = int(math.floor(k0)) - L
    hi = int(math.ceil(k0)) + L + len(x)
    if lo < 0 or hi > len(other):
        return None
    y = other[lo:hi].astype(float)
    y -= y.mean()

    nfft = 1 << int(math.ceil(math.log2(len(x) + len(y))))
    X = np.fft.rfft(x, nfft)
    Y = np.fft.rfft(y, nfft)
    R = np.conj(X) * Y
    R = R / (np.abs(R) ** 0.8 + 1e-12) * _band_weights(nfft, other_fs)   # beta-PHAT
    cc = np.fft.irfft(R, nfft)[: len(y) - len(x) + 1]     # cc[m] ~ sum x[n] y[n+m]
    m = int(np.argmax(cc))

    frac = 0.0                                             # sub-sample peak
    if 0 < m < len(cc) - 1:
        a, b, c = cc[m - 1], cc[m], cc[m + 1]
        den = a - 2 * b + c
        if den < 0:
            frac = 0.5 * (a - c) / den

    seg = y[m:m + len(x)]
    corr = float(np.dot(x, seg) / (np.linalg.norm(x) * np.linalg.norm(seg) + 1e-12))

    t_y = other_start + (lo + m + frac) / other_fs         # time of the aligned sample
    return t_y - t_x, corr


def arrival_times(clips, t_ref, max_lag):
    """
    clips: node_id -> (start_epoch, fs, samples). Returns (ref_node,
    {node_id: (arrival_time, corr)}) with times on the nodes' common clock.
    """
    # Reference: the clip with the loudest sound near the detection time.
    best, best_amp = None, -1.0
    for nid, (start, fs, s) in clips.items():
        a = max(0, int((t_ref - 0.05 - start) * fs))
        b = min(len(s), int((t_ref + 0.15 - start) * fs))
        if b - a < 64:
            continue
        amp = float(np.max(np.abs(s[a:b].astype(float) - s[a:b].mean())))
        if amp > best_amp:
            best, best_amp = nid, amp
    if best is None:
        return None, {}

    start, fs, ref = clips[best]
    a = max(0, int((t_ref - 0.05 - start) * fs))
    b = min(len(ref), int((t_ref + 0.15 - start) * fs))
    region = np.abs(ref[a:b].astype(float) - ref[a:b].mean())
    pk = a + int(np.argmax(region))
    seg_a = max(0, pk - int(0.03 * fs))                    # 30 ms before the peak
    seg_b = min(len(ref), pk + int(0.09 * fs))             # 90 ms after
    t_peak = start + pk / fs

    out = {best: (t_peak, 1.0)}
    for nid, (o_start, o_fs, other) in clips.items():
        if nid == best:
            continue
        r = measure_delay(ref, start, fs, seg_a, seg_b, other, o_start, o_fs, max_lag)
        if r is None:
            print(f"[XCORR] {nid}: clip does not cover the search window")
            continue
        delay, corr = r
        out[nid] = (t_peak + delay, corr)
    return best, out


def max_baseline(node_ids):
    pos = [node_position(n) for n in node_ids]
    if any(p is None for p in pos):
        return None
    o = pos[0]
    xy = [gps_to_xy(p[0], p[1], o[0], o[1]) for p in pos]
    return max(math.dist(p, q) for p in xy for q in xy)


# ── TDOA solver ───────────────────────────────────────────────────────────────

def localize(times, positions):
    """times: node -> seconds, positions: node -> (lat, lon). Returns
    ((lat, lon), rms_residual_m) or None."""
    nodes = list(times)
    o = positions[nodes[0]]
    P = np.array([gps_to_xy(*positions[n], o[0], o[1]) for n in nodes], float)
    t = np.array([times[n] for n in nodes], float)
    r = int(np.argmin(t))
    rd = SPEED_OF_SOUND * (t - t[r])
    others = [i for i in range(len(nodes)) if i != r]

    def residuals(p):
        d = np.linalg.norm(P - p, axis=1)
        return (d[others] - d[r]) - rd[others]

    c = P.mean(axis=0)
    size = max(1.0, float(np.max(np.linalg.norm(P - c, axis=1))))
    starts = [c] + [c + rad * np.array([math.cos(a), math.sin(a)])
                    for rad in (size, 3 * size, 10 * size)
                    for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
    best = None
    for s0 in starts:
        try:
            sol = least_squares(residuals, s0)
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return None

    if float(np.linalg.norm(best.x - c)) > 500:
        print("[TDOA] result more than 500 m from the nodes — rejected")
        return None
    rms = float(np.sqrt(np.mean(best.fun ** 2))) if len(best.fun) else 0.0
    return xy_to_gps(best.x[0], best.x[1], o[0], o[1]), rms


# ── Event handling ────────────────────────────────────────────────────────────

def online_nodes():
    now = time.time()
    return {n for n, t in _last_seen.items() if now - t < ONLINE_SEC}


def on_detection(data):
    node_id = data.get("node_id", "unknown")
    try:
        ts = float(data.get("timestamp"))
    except (TypeError, ValueError):
        print(f"[WARN] No timestamp in detection from {node_id}")
        return
    print(f"[recv] detection {node_id}  ts={ts:.6f}  peak={data.get('peak')}")

    with _lock:
        for ev in _events:
            if abs(ts - ev["t_ref"]) <= EVENT_MERGE_SEC:
                ev["dets"][node_id] = ts
                ev["expected"].add(node_id)
                print(f"[event {ev['req']}] {node_id} also triggered "
                      f"(dt={1000 * (ts - ev['t_ref']):+.2f} ms)")
                return
        req = next(_req_ids)
        ev = {"req": req, "t_ref": ts, "opened": time.time(),
              "dets": {node_id: ts}, "clips": {},
              "expected": online_nodes() | {node_id},
              "calib": time.time() < _calib_armed_until}
        _events.append(ev)

    t0_us = int(round((ts - FETCH_PRE_SEC) * 1e6))
    s, us = divmod(t0_us, 1_000_000)
    _client.publish("gunshot/cmd/fetch", json.dumps(
        {"req": req, "s": s, "us": us, "n": int(FETCH_LEN_SEC * FS_NOMINAL)}))
    print(f"[event {req}] opened by {node_id}; fetching audio from "
          f"{sorted(ev['expected'])}")


def on_clip(node_id, payload):
    if len(payload) < CLIP_HDR.size:
        return
    magic, req, start, fs, count = CLIP_HDR.unpack_from(payload)
    if magic != b"GSC1":
        return
    samples = np.frombuffer(payload, dtype="<i2", offset=CLIP_HDR.size, count=count)
    with _lock:
        ev = next((e for e in _events if e["req"] == req), None)
        if ev is None:
            return
        ev["clips"][node_id] = (start, float(fs), samples) if count else None
        ev["expected"].add(node_id)
    print(f"[event {req}] clip from {node_id}: "
          + (f"{count} samples, fs={fs:.2f}" if count else "EMPTY (node had no audio)"))
    if count:
        _post(f"/node_audio/{node_id}", data=samples.tobytes(),
              headers={"Content-Type": "application/octet-stream"})


def resolve_event(ev):
    global _calib_armed_until
    req = ev["req"]
    clips = {n: c for n, c in ev["clips"].items() if c is not None}
    print(f"\n{'=' * 60}\n[event {req}] resolving: detected by {sorted(ev['dets'])}, "
          f"audio from {sorted(clips)}")

    # 1. ML on the detecting nodes' audio (skipped for the sync clap).
    prob = None
    if not ev["calib"]:
        probs = []
        t_first = min(ev["dets"].values())     # a late trigger (echo) must not shift the window
        for nid in ev["dets"]:
            if nid not in clips:
                continue
            start, fs, s = clips[nid]
            a = int((t_first - start) * fs) - int(0.01 * fs)
            a = min(max(0, a), max(0, len(s) - ML_LEN))      # always a full window inside the clip
            try:
                probs.append(classify_samples(s[a:a + ML_LEN], fs))
            except Exception as e:
                print(f"[ML] {nid}: classifier error ({e}) — not counted")
        if probs:
            prob = max(probs)
            print(f"[ML] gunshot probability {prob * 100:.1f}%")
            if prob < GUNSHOT_MIN_CONFIDENCE:
                print(f"[event {req}] not a gunshot — ignored\n{'=' * 60}")
                save_to_db(clips, kind="rejected", saved_at=time.time(), sound_time=t_first,
                           ml_prob=round(prob, 4), detected_by=sorted(ev["dets"]))
                return
        else:
            print("[ML] no audio from detecting nodes — not classified")

    # 2. Arrival times by cross-correlation.
    ids = list(clips)
    base = max_baseline(ids) if ids else None
    max_lag = (base / SPEED_OF_SOUND + 0.003) if base else 0.05
    ref, arr = arrival_times(clips, ev["t_ref"], max_lag) if clips else (None, {})
    for nid in sorted(arr):
        t, corr = arr[nid]
        mark = "" if corr >= MIN_CORR else "  (weak, not used)"
        print(f"[XCORR] {nid}: {1000 * (t - arr[ref][0]):+8.3f} ms vs {ref}  corr={corr:.2f}{mark}")
    good = {n: t for n, (t, corr) in arr.items() if corr >= MIN_CORR}

    # 3. Sync calibration clap.
    if ev["calib"]:
        mid = node_layout.center()
        missing = [n for n in clips if node_layout.is_measured(n) and n not in good]
        if mid is None or missing or len(good) < 3:
            print(f"[SYNC] failed: need all nodes clearly ({len(good)} usable) "
                  f"and a calibrated layout — clap again")
            _post("/sync_result", json={"ok": False,
                                        "msg": f"only {len(good)} nodes heard it clearly — clap again"})
            print("=" * 60)
            return
        raw = {}
        for n, t in good.items():
            p = node_position(n)
            if p is None:
                continue
            raw[n] = t - math.dist(gps_to_xy(*p, *mid), (0.0, 0.0)) / SPEED_OF_SOUND
        mean = sum(raw.values()) / len(raw)
        offsets = {n: v - mean for n, v in raw.items()}
        node_layout.set_clock_offsets(offsets)
        _calib_armed_until = 0.0
        txt = ", ".join(f"{n} {1000 * v:+.3f} ms" for n, v in sorted(offsets.items()))
        print(f"[SYNC] saved clock offsets: {txt}\n{'=' * 60}")
        _post("/sync_result", json={"ok": True, "offsets_ms":
                                    {n: round(1000 * v, 3) for n, v in offsets.items()}})
        return

    record = {"sound_time": min(ev["dets"].values()),
              "ml_prob": None if prob is None else round(prob, 4),
              "detected_by": sorted(ev["dets"]),
              "correlations": {n: round(float(corr), 3) for n, (_, corr) in sorted(arr.items())}}

    # 4. Remove the measured per-node offsets, then locate.
    offs = node_layout.clock_offsets()
    times = {n: t - offs.get(n, 0.0) for n, t in good.items()}
    positions = {n: node_position(n) for n in times}
    positions = {n: p for n, p in positions.items() if p is not None}
    times = {n: t for n, t in times.items() if n in positions}

    if len(times) >= cfg.MIN_NODES_FOR_TDOA:
        res = localize(times, positions)
        if res is not None:
            (lat, lon), rms = res
            print(f"*** TDOA LOCATED with {len(times)} nodes: ({lat:.7f}, {lon:.7f})  "
                  f"fit error {rms:.2f} m ***\n{'=' * 60}")
            show_and_save("located", clips, record, "server_tdoa", lat, lon, len(times),
                          nodes_used=sorted(times), fit_error_m=round(rms, 2))
            return

    det = min(ev["dets"], key=ev["dets"].get)
    p = node_position(det)
    print(f"*** only {len(times)} node(s) usable — showing nearest node {det} ***\n{'=' * 60}")
    if p:
        show_and_save("fallback", clips, record, det, p[0], p[1], len(times))
    else:
        save_to_db(clips, kind="fallback", saved_at=time.time(), source=det,
                   num_nodes=len(times), **record)


# ── MQTT ─────────────────────────────────────────────────────────────────────

def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[MQTT] Connected to {cfg.BROKER_HOST}:{cfg.BROKER_PORT}")
    for t in (cfg.TOPIC_WILDCARD, "gunshot/clip/#", "gunshot/status/#", "gunshot/cmd/calibrate",
              "gunshot/cmd/anchor"):
        client.subscribe(t)
    print("[MQTT] Subscribed to detections, clips, status and calibrate")


def on_status(payload):
    try:
        data = json.loads(payload.decode())
    except Exception:
        return
    node_id = data.get("node_id")
    if not node_id:
        return
    now = time.time()
    _last_seen[node_id] = now
    if isinstance(data.get("lat"), (int, float)) and isinstance(data.get("lon"), (int, float)):
        _node_gps[node_id] = (data["lat"], data["lon"])
        node_layout.update_anchor(node_id, data["lat"], data["lon"], data.get("gps"))
    if isinstance(data.get("clock"), (int, float)):
        data["clock_err_ms"] = round(1000 * (data["clock"] - now), 1)
    off = node_layout.clock_offsets().get(node_id)
    if off is not None:
        data["sync_ms"] = round(1000 * off, 3)
    cal = node_layout.position(node_id)
    if cal:
        data["gps_lat"], data["gps_lon"] = data.get("lat"), data.get("lon")
        data["lat"], data["lon"] = cal
        data["calib"] = "CAL LOCKED" if node_layout.anchor_locked() else "CAL"
        data["anchor_locked"] = node_layout.anchor_locked()
    elif node_layout.is_measured(node_id):
        data["calib"] = "waiting for node_0 GPS"
    _post("/node", json=data)


def on_message(client, userdata, msg):
    global _calib_armed_until
    topic = msg.topic
    try:
        if topic.startswith("gunshot/status/"):
            on_status(msg.payload)
        elif topic.startswith("gunshot/clip/"):
            on_clip(topic.split("/")[-1], msg.payload)
        elif topic == "gunshot/cmd/calibrate":
            data = json.loads(msg.payload.decode() or "{}")
            if data.get("arm"):
                _calib_armed_until = time.time() + CALIB_ARM_SEC
                print("[SYNC] armed — clap once in the middle of the nodes")
            else:
                _calib_armed_until = 0.0
                print("[SYNC] cancelled")
        elif topic == "gunshot/cmd/anchor":
            data = json.loads(msg.payload.decode() or "{}")
            if data.get("lock"):
                a = node_layout.lock_anchor()
                print(f"[LAYOUT] node_0 position LOCKED at {a}" if a else
                      "[LAYOUT] cannot lock: no node_0 position yet")
            else:
                node_layout.unlock_anchor()
                print("[LAYOUT] node_0 position unlocked — following live GPS")
        elif topic.startswith(cfg.TOPIC_BASE + "/"):
            on_detection(json.loads(msg.payload.decode()))
    except Exception as e:
        print(f"[WARN] error handling {topic}: {e}")


def process_loop():
    """Resolve events once every expected clip arrived, or on timeout."""
    while True:
        time.sleep(0.05)
        now = time.time()
        ready = []
        with _lock:
            keep = []
            for ev in _events:
                have = set(ev["clips"])
                if ev["expected"] <= have or now - ev["opened"] > CLIP_WAIT_SEC:
                    ready.append(ev)
                else:
                    keep.append(ev)
            _events[:] = keep
        for ev in ready:
            try:
                resolve_event(ev)
            except Exception as e:
                print(f"[WARN] event {ev['req']} failed: {e}")


def main():
    global _client
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="gunshot_server")
    except AttributeError:
        client = mqtt.Client(client_id="gunshot_server")
    _client = client
    client.on_connect = on_connect
    client.on_message = on_message

    print(f"[INFO] Connecting to broker at {cfg.BROKER_HOST}:{cfg.BROKER_PORT} …")
    client.connect(cfg.BROKER_HOST, cfg.BROKER_PORT, cfg.KEEPALIVE)
    threading.Thread(target=process_loop, daemon=True).start()
    print("[INFO] Server running. Waiting for detection events …")
    client.loop_forever()


if __name__ == "__main__":
    main()
