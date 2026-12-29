#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

FB_HOME="${FB_HOME:-$HOME/frostbite}"
export PYTHONPATH="$FB_HOME/python:$FB_HOME"
LOCK_FILE="$FB_HOME/run/nightly.lock"
LOG_FILE="$FB_HOME/logs/nightly.log"
STATE_DB="$FB_HOME/data/frostbite.db"
LAST_RUN_FILE="$FB_HOME/run/last_nightly_ok_ts"
UDS_SOCK="${FB_UDS_SOCK:-/data/data/com.termux/files/usr/tmp/frostbite.sock}"
MIN_FREE_MB=64
MIN_AVAIL_RAM_MB=450
MAX_SOC_C=52
MAX_BATT_C=42

mkdir -p "$FB_HOME/run" "$FB_HOME/logs" "$FB_HOME/data"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date -Is)] SKIP: nightly lock held" >> "$LOG_FILE"
  exit 0
fi

run_c2() {
  taskset -c 4-7 nice -n 15 ionice -c 3 "$@"
}

read_mem_avail_mb() {
  awk '/MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo 1000
}

read_free_disk_mb() {
  python3 -c "import os; st=os.statvfs('$FB_HOME/data'); print((st.f_bavail*st.f_frsize)//1048576)" 2>/dev/null || df -k "$FB_HOME/data" | awk 'NR==2 {printf "%d", $4/1024}'
}

read_max_soc_c() {
  local max_mc=0 v
  for f in /sys/class/thermal/thermal_zone*/temp; do
    [ -r "$f" ] || continue
    v=$(cat "$f" 2>/dev/null || echo 0)
    [ "$v" -gt "$max_mc" ] 2>/dev/null && max_mc="$v"
  done
  echo $((max_mc / 1000))
}

read_batt_c() {
  local raw
  raw=$(cat /sys/class/power_supply/battery/temp 2>/dev/null || echo 0)
  echo $((raw / 10))
}

log() { echo "[$(date -Is)] $*" >> "$LOG_FILE"; }

MEM_MB=$(read_mem_avail_mb)
DISK_MB=$(read_free_disk_mb)
SOC_C=$(read_max_soc_c)
BATT_C=$(read_batt_c)

if [ "$MEM_MB" -lt "$MIN_AVAIL_RAM_MB" ]; then
  log "ABORT preflight: MemAvailable=${MEM_MB}MB < ${MIN_AVAIL_RAM_MB}MB"
  exit 0
fi
if [ "$DISK_MB" -lt "$MIN_FREE_MB" ]; then
  log "ABORT preflight: FreeDisk=${DISK_MB}MB < ${MIN_FREE_MB}MB (running emergency GC only)"
  run_c2 python3 -m frostbite_train.maintenance --db "$STATE_DB" --emergency-gc >> "$LOG_FILE" 2>&1 || true
  exit 0
fi
if [ "$SOC_C" -ge "$MAX_SOC_C" ] || [ "$BATT_C" -ge "$MAX_BATT_C" ]; then
  log "ABORT preflight: Thermal SoC=${SOC_C}C Batt=${BATT_C}C"
  exit 0
fi

run_c2 python3 -m frostbite_evolve.verify_constitution \
  --constitution "$FB_HOME/constitution/constitution.json" \
  --evaluator "$FB_HOME/constitution/eval_sealed.py" \
  --trust-anchor "$FB_HOME/constitution/trust_anchor.json" >> "$LOG_FILE" 2>&1 || {
    log "CRITICAL: Ed25519 constitution verification failed; locking evolution, keeping live serve."
    exit 1
  }

run_c2 python3 -m frostbite_train.maintenance \
  --db "$STATE_DB" --checkpoint-truncate --prune-days 30 --probe-media-provider >> "$LOG_FILE" 2>&1

run_c2 python3 -m frostbite_train.nightly_pipeline \
  --db "$STATE_DB" \
  --bundle-dir "$FB_HOME/data/bundles" \
  --max-ram-mb 512 \
  --max-soc-c "$MAX_SOC_C" \
  --threads 4 >> "$LOG_FILE" 2>&1

run_c2 python3 -m frostbite_train.vision_autonomy_tick \
  --db "$STATE_DB" \
  --bundle-dir "$FB_HOME/data/bundles" \
  --max-ram-mb 512 \
  --max-soc-c "$MAX_SOC_C" \
  --threads 4 >> "$LOG_FILE" 2>&1

run_c2 python3 -m frostbite_train.promote_bundle \
  --bundle-dir "$FB_HOME/data/bundles" \
  --uds "$UDS_SOCK" \
  --parity-tol 0.001 \
  --max-bundle-mb 5.0 \
  --max-p99-ms 35.0 \
  --min-ess-ratio 0.35 >> "$LOG_FILE" 2>&1

run_c2 python3 -m frostbite_evolve.nightly_tick \
  --db "$STATE_DB" \
  --max-trials 12 \
  --max-soc-c "$MAX_SOC_C" >> "$LOG_FILE" 2>&1 || log "WARN: evolve tick exited non-zero (live serve unaffected)"

date +%s > "$LAST_RUN_FILE"
log "OK: nightly pipeline completed (Mem=${MEM_MB}MB Disk=${DISK_MB}MB SoC=${SOC_C}C)"
