"""
event_db.py - Permanent event history (SQLite) and audio clips (WAV).

mqtt_server.py writes one row per processed event, plus each node's clip.
app.py reads them for the map (after a restart) and the /history page.

Files, next to this script:
  data/events.db                       the database
  data/clips/2026-12-22/ev00012_node_0.wav   the audio of event 12 from node_0

Event types (column "kind"):
  located   position computed by TDOA from 3 or more nodes
  fallback  fewer than 3 usable nodes: shown at the first-triggered node
  rejected  the ML classifier said it is not a gunshot (not on the map)
"""

import json
import os
import sqlite3
import wave
from contextlib import closing
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
DB_PATH = os.path.join(DATA_DIR, "events.db")
CLIP_DIR = os.path.join(DATA_DIR, "clips")

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    saved_at     TEXT NOT NULL,      -- Pi local time, as shown on the dashboard
    sound_time   REAL,               -- GPS time of the first detection, Unix seconds (UTC)
    delay_s      REAL,               -- saved_at minus sound_time: detection-to-result time
    kind         TEXT NOT NULL,      -- located / fallback / rejected
    source       TEXT,               -- server_tdoa, or the node shown for a fallback
    lat          REAL,
    lon          REAL,
    anchor       TEXT,               -- node the offsets below are measured from
    rel_e        REAL,               -- meters east of the anchor
    rel_n        REAL,               -- meters north of the anchor
    num_nodes    INTEGER,
    nodes_used   TEXT,               -- JSON list
    fit_error_m  REAL,
    ml_prob      REAL,               -- gunshot probability 0-1
    detected_by  TEXT,               -- JSON list: nodes that triggered
    correlations TEXT,               -- JSON: node -> correlation with the reference
    on_map       INTEGER NOT NULL DEFAULT 1   -- 0 after "Clear" on the dashboard
);
CREATE TABLE IF NOT EXISTS clips (
    event_id     INTEGER NOT NULL REFERENCES events(id),
    node_id      TEXT NOT NULL,
    start_time   REAL,               -- time of the first sample, Unix seconds (UTC)
    sample_rate  REAL,
    file         TEXT NOT NULL,      -- path relative to data/clips
    PRIMARY KEY (event_id, node_id)
);
"""

_ready = False


def _connect():
    global _ready
    os.makedirs(CLIP_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=5)
    con.row_factory = sqlite3.Row
    if not _ready:
        con.execute("PRAGMA journal_mode=WAL")    # reader and writer do not block each other
        con.executescript(SCHEMA)
        _ready = True
    return con


def save_event(kind, saved_at, sound_time=None, source=None, lat=None, lon=None,
               anchor=None, rel_e=None, rel_n=None, num_nodes=None, nodes_used=None,
               fit_error_m=None, ml_prob=None, detected_by=None, correlations=None):
    """Store one event and return its id."""
    delay = None if sound_time is None else round(saved_at - sound_time, 3)
    text = datetime.fromtimestamp(saved_at).strftime("%Y-%m-%d %H:%M:%S")
    with closing(_connect()) as con, con:
        cur = con.execute(
            "INSERT INTO events (saved_at, sound_time, delay_s, kind, source, lat, lon, anchor,"
            " rel_e, rel_n, num_nodes, nodes_used, fit_error_m, ml_prob, detected_by,"
            " correlations, on_map) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (text, sound_time, delay, kind, source, lat, lon, anchor, rel_e, rel_n, num_nodes,
             json.dumps(nodes_used) if nodes_used is not None else None, fit_error_m, ml_prob,
             json.dumps(detected_by) if detected_by is not None else None,
             json.dumps(correlations) if correlations is not None else None,
             0 if kind == "rejected" or lat is None else 1))
        return cur.lastrowid


def save_clips(event_id, clips):
    """clips: node_id -> (start_epoch, fs, int16 samples). Unmodified audio, one WAV each."""
    day = datetime.now().strftime("%Y-%m-%d")
    os.makedirs(os.path.join(CLIP_DIR, day), exist_ok=True)
    rows = []
    for node_id, (start, fs, samples) in clips.items():
        safe = "".join(ch for ch in node_id if ch.isalnum() or ch in "_-")
        rel = f"{day}/ev{event_id:05d}_{safe}.wav"
        with wave.open(os.path.join(CLIP_DIR, rel), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(round(fs)))
            w.writeframes(samples.astype("<i2").tobytes())
        rows.append((event_id, node_id, start, fs, rel))
    with closing(_connect()) as con, con:
        con.executemany("INSERT OR REPLACE INTO clips VALUES (?,?,?,?,?)", rows)


def _as_dict(row):
    d = dict(row)
    for k in ("nodes_used", "detected_by", "correlations"):
        d[k] = json.loads(d[k]) if d[k] else None
    return d


def list_events(limit=None):
    """All events, newest first, each with its list of clip node names."""
    with closing(_connect()) as con:
        rows = con.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?",
                           (-1 if limit is None else limit,)).fetchall()
        nodes = {}
        for c in con.execute("SELECT event_id, node_id FROM clips ORDER BY node_id"):
            nodes.setdefault(c["event_id"], []).append(c["node_id"])
    return [dict(_as_dict(r), clips=nodes.get(r["id"], [])) for r in rows]


def map_events(limit=50):
    """Events still shown on the map, newest first, in the dashboard's format."""
    with closing(_connect()) as con:
        rows = con.execute("SELECT * FROM events WHERE on_map = 1 ORDER BY id DESC LIMIT ?",
                           (limit,)).fetchall()
    out = []
    for r in map(_as_dict, rows):
        ev = {"node_id": r["source"], "timestamp": r["saved_at"], "event_id": r["id"]}
        for k in ("lat", "lon", "num_nodes", "anchor", "rel_e", "rel_n", "nodes_used", "fit_error_m"):
            if r[k] is not None:
                ev[k] = r[k]
        out.append(ev)
    return out


def clear_map():
    """Take all events off the map. Nothing is deleted."""
    with closing(_connect()) as con, con:
        con.execute("UPDATE events SET on_map = 0 WHERE on_map = 1")


def clip_path(event_id, node_id):
    with closing(_connect()) as con:
        row = con.execute("SELECT file FROM clips WHERE event_id = ? AND node_id = ?",
                          (event_id, node_id)).fetchone()
    return os.path.join(CLIP_DIR, row["file"]) if row else None
