"""
mqtt_config.py
Settings shared by mqtt_server.py and mqtt_publisher.py.

For REAL HARDWARE: only BROKER_HOST and ORIGIN_* need your attention.
Node positions are no longer hardcoded — each ESP32 reports its own GPS
lat/lon in every message, and the server uses those directly.
"""

# ── Broker ────────────────────────────────────────────────────────────────────
# When running on your laptop:  use your laptop's LAN IP (not "localhost"),
# because the ESP32 boards need to reach it over WiFi.
# Find your IP with:  ipconfig  (Windows) / ifconfig  (Linux / Mac)
#
# Example: BROKER_HOST = "192.168.1.100"
# When moved to Raspberry Pi, change this to the Pi's IP.
BROKER_HOST = "localhost"        # broker runs on this same laptop
BROKER_PORT = 1883
KEEPALIVE   = 60

# ── Topics ────────────────────────────────────────────────────────────────────
TOPIC_BASE     = "gunshot/detections"
TOPIC_WILDCARD = f"{TOPIC_BASE}/#"   # server subscribes to all nodes
TOPIC_RESULT   = "gunshot/location"  # server publishes located events

def node_topic(node_id: str) -> str:
    return f"{TOPIC_BASE}/{node_id}"

# ── Event grouping ────────────────────────────────────────────────────────────
# Detections within this many seconds of each other are treated as one event.
# Must be > max_travel_time_across_deployment_area / speed_of_sound.
# 0.5 s covers a 170 m deployment area with margin.
GROUP_WINDOW_SEC = 1.5

# Minimum number of nodes that must report before TDOA runs.
# 3 nodes → unique 2-D solution. 4 nodes → over-determined (more accurate).
MIN_NODES_FOR_TDOA = 3

# ── GPS origin ────────────────────────────────────────────────────────────────
# Used when converting a TDOA-solved (x, y) offset back to GPS lat/lon.
# Set this to any point inside your deployment area; the exact value only
# shifts the displayed pin slightly — use your actual site coordinates.
ORIGIN_LAT = 32.1133
ORIGIN_LON = 34.8044

# ── Dashboard ─────────────────────────────────────────────────────────────────
DASHBOARD_URL = "http://localhost:5000/event"
