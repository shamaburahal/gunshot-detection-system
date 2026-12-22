#!/bin/bash
# Starts (or restarts) the gunshot server, the dashboard and the ngrok tunnel.
#   Usage on the Pi:  ~/gunshot-server/start.sh
cd "$(dirname "$(readlink -f "$0")")" || exit 1
mkdir -p logs data

pkill -f '[m]qtt_server\.py'
pkill -f 'python3.* [a]pp\.py'
pkill -x ngrok
sleep 1

# Logs are kept in logs/ and appended, so a reboot does not erase them.
nohup python3 -u app.py         >> logs/app.log   2>&1 < /dev/null &
nohup python3 -u mqtt_server.py >> logs/mqtt.log  2>&1 < /dev/null &
nohup ngrok http 5000 --log=stdout > logs/ngrok.log 2>&1 < /dev/null &

echo "Starting, please wait about 15 seconds..."
sleep 15
ok() { if eval "$2" > /dev/null 2>&1; then echo "  OK      $1"; else echo "  FAILED  $1   (see $3)"; fi; }
ok "Mosquitto broker"  "systemctl is-active --quiet mosquitto"               "systemctl status mosquitto"
ok "Processing server" "pgrep -f '[m]qtt_server\.py'"              "logs/mqtt.log"
ok "Dashboard"         "curl -sf http://localhost:5000/nodes"                "logs/app.log"
ok "Event database"    "curl -sf http://localhost:5000/history/data"         "logs/app.log"
ok "Public address"    "curl -s http://localhost:4040/api/tunnels | grep -q https" "logs/ngrok.log"
curl -s http://localhost:4040/api/tunnels | grep -o 'https://[^"]*' | head -1 | sed 's/^/  Open:   /'
