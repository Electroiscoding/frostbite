#!/data/data/com.termux/files/usr/bin/bash
# 1-Minute Self-Healing Watchdog for Redmi 9i (flock-guarded)
set -euo pipefail

export HOME="${HOME:-/data/data/com.termux/files/home}"
export PREFIX="${PREFIX:-/data/data/com.termux/files/usr}"
export PATH="$PREFIX/bin:$PATH"
export TMPDIR="${TMPDIR:-$PREFIX/tmp}"
export FROSTBITE_UDS_ENABLED=1

FB_HOME="$HOME/frostbite"
LOCK_PID="$FB_HOME/run/watchdog.pid"
LOG_FILE="$FB_HOME/logs/watchdog.log"
UDS_SOCK="$TMPDIR/frostbite.sock"
DB_PATH="$FB_HOME/data/frostbite.db"
BUNDLE_PATH="$FB_HOME/models/frost_rank_prod.fbm"

mkdir -p "$FB_HOME/run" "$FB_HOME/logs" "$FB_HOME/data"
if [ -f "$LOCK_PID" ] && kill -0 "$(cat "$LOCK_PID" 2>/dev/null || echo 0)" 2>/dev/null; then
  exit 0
fi
echo $$ > "$LOCK_PID"
trap 'rm -f "$LOCK_PID"' EXIT

log() { echo "[$(date -Is)] $*" >> "$LOG_FILE"; }

# 0. SELinux-proof thermal proxy check
THERM_OUT="$("$FB_HOME/ops/redmi9i/thermal_guard.sh" 2>/dev/null || true)"

# 1. frostbite-serve health check & respawn (Cluster 1: cpu0..3)
if ! curl -sf --max-time 2 --unix-socket "$UDS_SOCK" http://localhost/v1/health >/dev/null 2>&1; then
  log "RESPAWN: frostbite-serve unhealthy/dead, restarting..."
  for p in $(pgrep -f "^$FB_HOME/build/frostbite-serve" 2>/dev/null || true); do kill -9 "$p" 2>/dev/null || true; done
  setsid nohup "$FB_HOME/build/frostbite-serve" \
    --uds "$UDS_SOCK" --db "$DB_PATH" --bundle "$BUNDLE_PATH" \
    --model-origin legacy_data_pt --model-stage B2 --tcp-port 18443 \
    > "$FB_HOME/logs/serve.log" 2>&1 < /dev/null 8>&- &
  sleep 2
fi

# 2. gateway.py check & respawn
if ! pgrep -f "^python3 -u $HOME/gateway.py" >/dev/null 2>&1; then
  log "RESPAWN: gateway.py dead, restarting..."
  cd "$HOME" && FROSTBITE_UDS_ENABLED=1 setsid nohup python3 -u "$HOME/gateway.py" > "$HOME/gateway.log" 2>&1 < /dev/null 8>&- &
fi

# 3. cloudflared tunnel check & respawn
if ! pgrep -x cloudflared >/dev/null 2>&1; then
  log "RESPAWN: cloudflared dead, restarting..."
  setsid nohup cloudflared tunnel --url http://127.0.0.1:8080 --protocol http2 --edge-ip-version 4 --no-autoupdate > "$HOME/cloudflared.log" 2>&1 < /dev/null 8>&- &
fi

# 4. Cluster-2 media_worker.py check & respawn (cpu4..7 = 0xf0, nice 15)
if ! pgrep -f "^python3 -u $FB_HOME/python/frostbite_train/media_worker.py" >/dev/null 2>&1; then
  log "RESPAWN: media_worker.py dead, starting on cpu4..7..."
  PYTHONPATH="$FB_HOME:$FB_HOME/python" setsid nohup taskset f0 nice -n 15 \
    python3 -u "$FB_HOME/python/frostbite_train/media_worker.py" \
    --db "$DB_PATH" --uds "$UDS_SOCK" > "$FB_HOME/logs/media_worker.log" 2>&1 < /dev/null 8>&- &
fi

# 5. Free disk < 100 MB -> emergency SQLite GC
DISK_MB=$(python3 -c "import os; st=os.statvfs('$FB_HOME/data'); print((st.f_bavail*st.f_frsize)//1048576)" 2>/dev/null || echo 1000)
if [ "$DISK_MB" -lt 100 ]; then
  log "LOW_DISK: ${DISK_MB}MB < 100MB, running emergency-gc..."
  PYTHONPATH="$FB_HOME:$FB_HOME/python" taskset f0 nice -n 15 \
    python3 -m frostbite_train.maintenance --db "$DB_PATH" --emergency-gc >> "$LOG_FILE" 2>&1 || true
fi

echo "watchdog_ok $THERM_OUT disk_mb=$DISK_MB"
