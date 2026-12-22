"""
simulate_events.py
------------------
Sends fake gunshot detection events to the dashboard so you can see it
working without any real hardware.

Run this in a SECOND terminal while app.py is already running:
    python simulate_events.py

It sends one random event every few seconds, using real GPS coordinates
around Tel Aviv University so the map looks realistic.
"""

import requests
import random
import time
from datetime import datetime

SERVER = "http://localhost:5000/event"

# 4 virtual node positions around Tel Aviv University campus
NODES = {
    "node_1": (32.1133, 34.8044),
    "node_2": (32.1141, 34.8061),
    "node_3": (32.1128, 34.8058),
    "node_4": (32.1120, 34.8042),
}

def random_nearby(lat, lon, spread=0.0003):
    """Add small random offset to simulate slight GPS imprecision."""
    return lat + random.uniform(-spread, spread), \
           lon + random.uniform(-spread, spread)

def send_event(node_id, lat, lon, confidence):
    payload = {
        "node_id": node_id,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "confidence": round(confidence, 3),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        r = requests.post(SERVER, json=payload, timeout=3)
        print(f"Sent  -> node={node_id}  conf={confidence*100:.0f}%  "
              f"lat={lat:.5f}  lon={lon:.5f}  [{r.status_code}]")
    except Exception as e:
        print(f"Error sending event: {e}")

def main():
    print("Simulator running. Sending events to dashboard...")
    print("Press Ctrl+C to stop.\n")
    count = 0
    while True:
        node_id = random.choice(list(NODES.keys()))
        base_lat, base_lon = NODES[node_id]
        lat, lon = random_nearby(base_lat, base_lon)
        confidence = random.uniform(0.72, 0.99)
        send_event(node_id, lat, lon, confidence)
        count += 1
        delay = random.uniform(3, 8)
        time.sleep(delay)

if __name__ == "__main__":
    main()
