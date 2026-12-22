"""
mqtt_publisher.py
Simulates real ESP32 nodes for testing the server without hardware.

Each "node" now publishes the same message format that the real firmware
sends — including GPS lat/lon and a Unix timestamp.  There is NO shared
event_id: the server groups detections purely by timestamp proximity,
exactly as it will do with real hardware.

Usage:
    python mqtt_publisher.py

Run AFTER mqtt_server.py is already listening.
When all ESP32 nodes are flashed and working, this file is no longer needed.
"""

import time
import json
import math
import random
import numpy as np
import paho.mqtt.client as mqtt

import mqtt_config as cfg

SPEED_OF_SOUND = 343.0  # m/s

# Simulated node GPS positions (lat/lon).
# These approximate a 10 x 10 m square around the config origin.
# Replace with your actual measured node positions for field testing.
METERS_PER_DEGREE_LAT = 111_320.0

def offset_to_gps(dx_m: float, dy_m: float) -> tuple[float, float]:
    """Convert (dx, dy) metres relative to ORIGIN to a GPS coordinate."""
    lat = cfg.ORIGIN_LAT + dy_m / METERS_PER_DEGREE_LAT
    lon = cfg.ORIGIN_LON + dx_m / (METERS_PER_DEGREE_LAT *
                                    math.cos(math.radians(cfg.ORIGIN_LAT)))
    return lat, lon

# Four simulated nodes at the corners of a 10 x 10 m square
SIM_NODES = {
    "node_0": offset_to_gps( 0.0,  0.0),
    "node_1": offset_to_gps(10.0,  0.0),
    "node_2": offset_to_gps(10.0, 10.0),
    "node_3": offset_to_gps( 0.0, 10.0),
}


def make_client(name: str) -> mqtt.Client:
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=name)
    except AttributeError:
        client = mqtt.Client(client_id=name)
    client.connect(cfg.BROKER_HOST, cfg.BROKER_PORT, cfg.KEEPALIVE)
    client.loop_start()
    return client


def gps_to_xy(lat: float, lon: float) -> tuple[float, float]:
    """Convert GPS lat/lon to local XY metres (relative to config ORIGIN)."""
    R = 6_371_000.0
    x = R * math.radians(lon - cfg.ORIGIN_LON) * math.cos(math.radians(cfg.ORIGIN_LAT))
    y = R * math.radians(lat - cfg.ORIGIN_LAT)
    return x, y


def simulate_one_gunshot(client: mqtt.Client):
    # Random source somewhere inside the node square
    src_lat, src_lon = offset_to_gps(random.uniform(1, 9), random.uniform(1, 9))
    src_x, src_y = gps_to_xy(src_lat, src_lon)

    base_time = time.time()

    print(f"\n>>> Simulated gunshot at ({src_x:.1f}, {src_y:.1f}) m  "
          f"[{time.strftime('%H:%M:%S')}]")

    for node_id, (node_lat, node_lon) in SIM_NODES.items():
        nx, ny = gps_to_xy(node_lat, node_lon)
        dist   = math.hypot(nx - src_x, ny - src_y)
        travel = dist / SPEED_OF_SOUND
        jitter = random.uniform(-0.0002, 0.0002)   # ±0.2 ms simulated clock noise

        payload = {
            "node_id":    node_id,
            "timestamp":  round(base_time + travel + jitter, 6),
            "lat":        round(node_lat, 7),
            "lon":        round(node_lon, 7),
            "confidence": round(random.uniform(0.75, 0.98), 3),
        }

        topic = cfg.node_topic(node_id)
        client.publish(topic, json.dumps(payload))
        print(f"    {node_id}  dist={dist:.1f} m  travel={travel*1000:.2f} ms  "
              f"ts={payload['timestamp']:.4f}")


def main():
    client = make_client("simulator")
    print(f"Simulator connected to {cfg.BROKER_HOST}:{cfg.BROKER_PORT}")
    print("Generating a gunshot every 5–9 seconds.  Press Ctrl+C to stop.")
    try:
        while True:
            simulate_one_gunshot(client)
            time.sleep(random.uniform(5, 9))
    except KeyboardInterrupt:
        print("\nStopping simulator.")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
