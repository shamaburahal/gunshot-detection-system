#!/bin/bash
# Runs at power-on (crontab @reboot): waits for the network and the clock, then runs start.sh.
#   Turn off automatic start:  crontab -e   and delete the line with autostart.sh
export PATH=/usr/local/bin:/usr/bin:/bin      # cron does not include /usr/local/bin (ngrok)
cd "$(dirname "$(readlink -f "$0")")" || exit 1
mkdir -p logs
exec >> logs/autostart.log 2>&1
running() { pgrep -f '[m]qtt_server\.py' > /dev/null && pgrep -f 'python3.* [a]pp\.py' > /dev/null; }

echo "=== power-on, up $(cut -d. -f1 /proc/uptime) s"
# At most 2 minutes: without internet the server still starts for the local network.
for i in $(seq 40); do
  curl -s -m 3 -o /dev/null https://ngrok.com && [ "$(timedatectl show -p NTPSynchronized --value)" = yes ] && break
  sleep 3
done
echo "$(date '+%F %T') network wait finished after $i checks"
if running; then echo "already started by hand, nothing to do"; exit 0; fi
./start.sh

# If the internet came late, ngrok may have stopped: start it again.
for i in $(seq 120); do
  pgrep -x ngrok > /dev/null || nohup ngrok http 5000 --log=stdout >> logs/ngrok.log 2>&1 < /dev/null &
  sleep 30
done
