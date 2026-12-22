# Gunshot Detection and Localization System Using Acoustic Sensors

Final project no. 3511, School of Electrical and Computer Engineering, Tel Aviv University.
Supervisor: Asi Barak.

**Authors:** [Sham Abu Rahal](https://github.com/shamaburahal) and [Laian Hawwa](https://github.com/laianhawwa)

Four low-cost sensor nodes listen for impulsive sounds. A Raspberry Pi matches the audio of all nodes, calculates the position of the source, shows it on a live map and saves every event in a database.

![System architecture](results/architecture.png)

## How it works

1. Each node (ESP32, SPH0645 microphone, ATGM336H GPS) records audio and time-stamps it with the GPS PPS signal.
2. When a node detects a loud impulse, the server requests the same time window from all nodes over MQTT.
3. A Random Forest classifier gives the probability that the sound is a gunshot.
4. Cross-correlation gives the time differences of arrival (TDOA), and least squares gives the position.
5. The event and its audio are saved in an SQLite database and shown on the dashboard.

## Test results

Rooftop test with four nodes in a 3.5 m x 2.5 m rectangle, with hand claps as the sound source:

| Test | Requirement | Result |
|---|---|---|
| Localization accuracy | at most 5-10 m | 0.79 m (one clap at the measured centre) |
| System latency | 2-8 s | 2.43 s (one measurement) |
| Detection accuracy | at least 75% | 4 of 4 clap series |

Background noise also produced false events, because the classifier threshold (`mqtt_server.py`) is set very low for clap tests. It must be raised for real use.

## Files

| File | Description |
|---|---|
| `node_firmware/` | ESP32 node firmware (Arduino) |
| `mqtt_server.py`, `mqtt_config.py` | Processing server and settings |
| `node_layout.py`, `node_layout.json` | Measured node positions and clock offsets |
| `event_db.py` | Event database (SQLite) and audio recordings |
| `app.py`, `templates/` | Dashboard: live map and event history |
| `features.py`, `train.py`, `detect.py`, `model.joblib` | Classifier: features, training, analysis, trained model |
| `tdoa_core.py`, `tdoa_sim.py`, `tdoa_eval.py` | Localization simulation |
| `mqtt_publisher.py`, `simulate_events.py` | Early simulation tools, not used by the final system |
| `start.sh`, `autostart.sh` | Manual and automatic start on the Raspberry Pi |
| `hardware_tests/` | Test sketches for the board, microphone and GPS |
| `results/` | Diagrams and simulation results |

The training recordings are not included.

## Node wiring

![Node wiring](results/node_wiring.png)

## Running the system

**Server (Raspberry Pi):** install the Mosquitto broker, `pip install -r requirements.txt`, set up ngrok for remote access (optional), and run `./start.sh`. The dashboard is on port 5000.

**Nodes:** open `node_firmware/node_firmware.ino` in the Arduino IDE (board "ESP32 Dev Module"; libraries PubSubClient, ArduinoJson 7 and TinyGPSPlus). Set `NODE_ID`, `WIFI_SSID`, `WIFI_PASSWORD` and `MQTT_HOST`, then upload.

**Before use:** enter the measured node positions in `node_layout.json`, wait until all nodes show "PPS OK", press "Sync clocks" and clap once at the exact centre of the nodes.
