"""
node_layout.py - calibrated node positions.

Node positions come from tape-measured offsets (node_layout.json) placed on the
map by one GPS anchor: the anchor node's latest live position (smoothed on the
node itself). The other nodes' own GPS readings are not used for position, so
the distances between nodes stay exact and the whole layout moves together.

Optional: set anchor_lat/anchor_lon in node_layout.json to pin the anchor to a
fixed, known point instead of the live GPS.
"""

import json
import math
import os

LAYOUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "node_layout.json")
EARTH_R = 6371000.0

_layout = {}
_live = None   # latest (lat, lon) of the anchor node


def _load():
    global _layout
    try:
        with open(LAYOUT_FILE, encoding="utf-8") as f:
            _layout = json.load(f)
    except FileNotFoundError:
        _layout = {}
    except Exception as e:
        print(f"[layout] cannot read {LAYOUT_FILE}: {e}")
        _layout = {}


def _save():
    tmp = LAYOUT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_layout, f, indent=2)
    os.replace(tmp, LAYOUT_FILE)


_load()


def anchor():
    """(lat, lon) of the anchor: fixed in the file if set, else its live GPS."""
    lat, lon = _layout.get("anchor_lat"), _layout.get("anchor_lon")
    if lat is not None and lon is not None:
        return lat, lon
    return _live


def update_anchor(node_id, lat, lon, gps_state):
    """Feed heartbeats; keeps the anchor node's latest good position."""
    global _live
    if node_id == _layout.get("anchor_node") and gps_state in ("LIVE", "LAST", "LOCKED", "OK"):
        _live = (lat, lon)


def anchor_locked():
    return _layout.get("anchor_lat") is not None and _layout.get("anchor_lon") is not None


def lock_anchor():
    """Freeze the anchor exactly where it is now. Returns the position or None."""
    a = anchor()
    if a is None:
        return None
    _layout["anchor_lat"], _layout["anchor_lon"] = float(a[0]), float(a[1])
    _save()
    return a


def unlock_anchor():
    """Go back to following the anchor node's live GPS."""
    _layout["anchor_lat"] = None
    _layout["anchor_lon"] = None
    _save()


def _local_xy(node_id):
    """(east, north) meters of a node from the anchor, or None if not measured."""
    off = _layout.get("nodes", {}).get(node_id)
    if off is None:
        return None
    x, y = float(off[0]), float(off[1])
    h = math.radians(float(_layout.get("heading_deg", 0)))
    east = x * math.cos(h) + y * math.sin(h)
    north = -x * math.sin(h) + y * math.cos(h)
    return east, north


def position(node_id):
    """Calibrated (lat, lon) of a node, or None if not available yet."""
    a = anchor()
    xy = _local_xy(node_id)
    if a is None or xy is None:
        return None
    east, north = xy
    lat = a[0] + math.degrees(north / EARTH_R)
    lon = a[1] + math.degrees(east / (EARTH_R * math.cos(math.radians(a[0]))))
    return lat, lon


def is_measured(node_id):
    return _local_xy(node_id) is not None


def center():
    """(lat, lon) of the middle of the measured layout, or None."""
    pts = [position(n) for n in _layout.get("nodes", {})]
    if not pts or any(p is None for p in pts):
        return None
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def clock_offsets():
    """node_id -> timing offset in seconds, measured by the sync clap."""
    return {n: float(v) / 1000.0 for n, v in _layout.get("clock_offsets_ms", {}).items()}


def set_clock_offsets(offsets_sec):
    _layout["clock_offsets_ms"] = {n: round(float(v) * 1000.0, 4) for n, v in offsets_sec.items()}
    _save()


if __name__ == "__main__":
    print("anchor:", anchor() or "live GPS of " + str(_layout.get("anchor_node")))
    for n in _layout.get("nodes", {}):
        print(f"  {n}: {_local_xy(n)} m (east, north) from anchor")
