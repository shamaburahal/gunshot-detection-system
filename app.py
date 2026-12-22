"""
app.py - Gunshot Detection Dashboard
"""

from flask import Flask, render_template, request, jsonify, Response, send_file
from collections import deque
from datetime import datetime
import array
import base64
import csv
import io
import json
import struct
import threading
import time
import wave

import event_db
import mqtt_config as cfg

app = Flask(__name__)

events = deque(maxlen=50)
try:                                    # put the saved events back on the map after a restart
    events.extend(event_db.map_events(50))
    print(f"[DB] {len(events)} saved event(s) loaded from {event_db.DB_PATH}")
except Exception as e:
    print(f"[DB] WARNING: saved events not loaded: {e}")
events_lock = threading.Lock()

# node_id -> latest heartbeat (lat, lon, gps, pps, last_seen, ...)
nodes = {}
nodes_lock = threading.Lock()

# ── MQTT (live audio + commands to nodes/server) ──────────────────────────────
LIVE_HDR = struct.Struct("<4sIdfI")
live_chunks = {}            # node_id -> deque of (seq, fs, pcm bytes)
live_seq = {}               # node_id -> next local sequence number
live_cmd_sent = {}          # node_id -> time the last "on" command was sent
live_lock = threading.Lock()
LIVE_RENEW_SEC = 3.0
sync_state = {"armed_until": 0.0, "result": None}

try:
    import paho.mqtt.client as mqtt

    def _on_connect(client, userdata, flags, reason_code, properties=None):
        client.subscribe("gunshot/live/#")

    def _on_message(client, userdata, msg):
        node_id = msg.topic.split("/")[-1]
        p = msg.payload
        if len(p) < LIVE_HDR.size:
            return
        magic, _seq, _start, fs, count = LIVE_HDR.unpack_from(p)
        if magic != b"GSL1" or len(p) < LIVE_HDR.size + 2 * count:
            return
        pcm = p[LIVE_HDR.size:LIVE_HDR.size + 2 * count]
        with live_lock:
            q = live_chunks.setdefault(node_id, deque(maxlen=40))
            seq = live_seq.get(node_id, 0)
            live_seq[node_id] = seq + 1
            q.append((seq, float(fs), pcm))

    try:
        mq = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="gunshot_dashboard")
    except AttributeError:
        mq = mqtt.Client(client_id="gunshot_dashboard")
    mq.on_connect = _on_connect
    mq.on_message = _on_message
    mq.connect_async(cfg.BROKER_HOST, cfg.BROKER_PORT, cfg.KEEPALIVE)
    mq.loop_start()
    HAVE_MQTT = True
except Exception as e:
    mq = None
    HAVE_MQTT = False
    print(f"[dashboard] MQTT unavailable, live audio and sync disabled: {e}")


def mqtt_send(topic, payload):
    if mq is None:
        return False
    return mq.publish(topic, json.dumps(payload)).rc == 0


# ── Pages and events ──────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/event", methods=["POST"])
def receive_event():
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "no JSON body"}), 400

    required = ("node_id", "lat", "lon")
    if not all(k in data for k in required):
        return jsonify({"error": "missing fields"}), 400

    data["timestamp"] = data.get("timestamp",
                                  datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    with events_lock:
        events.appendleft(dict(data))

    print(f"[event] {data['timestamp']}  node={data['node_id']}  "
          f"lat={data['lat']}  lon={data['lon']}")
    return jsonify({"status": "ok"}), 200

@app.route("/events/history")
def history():
    with events_lock:
        return jsonify(list(events))

@app.route("/events/clear", methods=["POST"])
def clear():
    """Clears the map only. The database keeps every event."""
    with events_lock:
        events.clear()
    try:
        event_db.clear_map()
    except Exception as e:
        print(f"[DB] WARNING: clear not saved: {e}")
    return jsonify({"status": "cleared"})

# ── Saved history (database) ──────────────────────────────────────────────────

@app.route("/history")
def history_page():
    return render_template("history.html")

@app.route("/history/data")
def history_data():
    return jsonify(event_db.list_events())

@app.route("/history/events.csv")
def history_csv():
    cols = ["id", "saved_at", "sound_time", "delay_s", "kind", "source", "lat", "lon",
            "rel_e", "rel_n", "num_nodes", "nodes_used", "fit_error_m", "ml_prob",
            "detected_by", "correlations"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(cols)
    for ev in reversed(event_db.list_events()):          # oldest first
        ev["nodes_used"] = " ".join(ev["nodes_used"] or [])
        ev["detected_by"] = " ".join(ev["detected_by"] or [])
        ev["correlations"] = " ".join(f"{n}:{c}" for n, c in (ev["correlations"] or {}).items())
        w.writerow([ev[c] for c in cols])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=gunshot_events.csv"})

@app.route("/history/audio/<int:event_id>/<node_id>.wav")
def history_audio(event_id, node_id):
    path = event_db.clip_path(event_id, node_id)
    try:
        return send_file(path, mimetype="audio/wav")
    except (TypeError, FileNotFoundError):
        return jsonify({"error": "no such clip"}), 404

# ── Nodes ─────────────────────────────────────────────────────────────────────

@app.route("/node", methods=["POST"])
def node_status():
    data = request.get_json(force=True, silent=True)
    if not data or "node_id" not in data:
        return jsonify({"error": "missing node_id"}), 400
    data["last_seen"] = time.time()
    with nodes_lock:
        nodes[data["node_id"]] = data
    return jsonify({"status": "ok"}), 200

@app.route("/nodes")
def list_nodes():
    now = time.time()
    with nodes_lock:
        out = []
        for n in nodes.values():
            d = dict(n, age=round(now - n["last_seen"], 1))
            clip = clips.get(n["node_id"])
            if clip:
                d["audio_time"] = clip[0]
            out.append(d)
        return jsonify(out)

# ── Last recorded clip per node ───────────────────────────────────────────────
clips = {}                  # node_id -> (received_at, raw int16 PCM bytes)
CLIP_RATE = 16000

@app.route("/node_audio/<node_id>", methods=["POST"])
def node_audio(node_id):
    raw = request.get_data()
    if not raw or len(raw) % 2:
        return jsonify({"error": "expected int16 PCM"}), 400
    with nodes_lock:
        clips[node_id] = (time.time(), raw)
    return jsonify({"status": "ok"}), 200

@app.route("/audio/<node_id>.wav")
def audio_wav(node_id):
    with nodes_lock:
        clip = clips.get(node_id)
    if not clip:
        return jsonify({"error": "no clip yet"}), 404
    # Peak-normalize so quiet clips are audible in the browser.
    samples = array.array("h", clip[1])
    peak = max((abs(s) for s in samples), default=0)
    if peak > 0:
        gain = 29000.0 / peak
        samples = array.array("h", (max(-32768, min(32767, int(s * gain))) for s in samples))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(CLIP_RATE)
        w.writeframes(samples.tobytes())
    return Response(buf.getvalue(), mimetype="audio/wav",
                    headers={"Cache-Control": "no-store"})

# ── Live listening ────────────────────────────────────────────────────────────

def _renew_live(node_id, force=False):
    now = time.time()
    with live_lock:
        if not force and now - live_cmd_sent.get(node_id, 0) < LIVE_RENEW_SEC:
            return True
        live_cmd_sent[node_id] = now
    return mqtt_send("gunshot/cmd/live", {"node": node_id, "on": True})

@app.route("/live/<node_id>/start", methods=["POST"])
def live_start(node_id):
    if not HAVE_MQTT:
        return jsonify({"error": "live audio unavailable on this server"}), 503
    with live_lock:
        live_chunks.pop(node_id, None)
    _renew_live(node_id, force=True)
    return jsonify({"status": "ok"})

@app.route("/live/<node_id>/stop", methods=["POST"])
def live_stop(node_id):
    mqtt_send("gunshot/cmd/live", {"node": node_id, "on": False})
    with live_lock:
        live_cmd_sent.pop(node_id, None)
    return jsonify({"status": "ok"})

@app.route("/live/<node_id>/chunks")
def live_get(node_id):
    """Chunks newer than ?after=SEQ (base64 int16). after=-1: only the newest."""
    _renew_live(node_id)              # keep the node streaming while someone listens
    after = request.args.get("after", default=-1, type=int)
    with live_lock:
        q = list(live_chunks.get(node_id, ()))
    if after < 0:
        q = q[-1:]
    else:
        q = [c for c in q if c[0] > after]
    return jsonify({"chunks": [{"seq": s, "fs": fs, "pcm": base64.b64encode(p).decode()}
                               for s, fs, p in q]})

# ── node_0 position lock ──────────────────────────────────────────────────────

@app.route("/anchor/<action>", methods=["POST"])
def anchor_lock(action):
    if action not in ("lock", "unlock"):
        return jsonify({"error": "use lock or unlock"}), 400
    if not mqtt_send("gunshot/cmd/anchor", {"lock": action == "lock"}):
        return jsonify({"error": "server not reachable over MQTT"}), 503
    return jsonify({"status": action})

# ── Clock sync ────────────────────────────────────────────────────────────────

@app.route("/sync/start", methods=["POST"])
def sync_start():
    if not mqtt_send("gunshot/cmd/calibrate", {"arm": True}):
        return jsonify({"error": "server not reachable over MQTT"}), 503
    sync_state["armed_until"] = time.time() + 120
    sync_state["result"] = None
    return jsonify({"status": "armed"})

@app.route("/sync/cancel", methods=["POST"])
def sync_cancel():
    mqtt_send("gunshot/cmd/calibrate", {"arm": False})
    sync_state["armed_until"] = 0.0
    return jsonify({"status": "cancelled"})

@app.route("/sync_result", methods=["POST"])
def sync_result():
    sync_state["result"] = request.get_json(force=True, silent=True) or {}
    if sync_state["result"].get("ok"):
        sync_state["armed_until"] = 0.0
    return jsonify({"status": "ok"})

@app.route("/sync/status")
def sync_status():
    left = sync_state["armed_until"] - time.time()
    return jsonify({"armed": left > 0, "seconds_left": max(0, int(left)),
                    "result": sync_state["result"]})

if __name__ == "__main__":
    print("Dashboard running at http://0.0.0.0:5000")
    app.run(host="0.0.0.0", debug=False, threaded=True, port=5000)
