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
STARTED_TS=$(date +%s)

mkdir -p "$FB_HOME/run" "$FB_HOME/logs" "$FB_HOME/data"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date -Is)] SKIP: nightly lock held" >> "$LOG_FILE"
  exit 0
fi

run_c2() {
  taskset f0 nice -n 15 "$@"
}

read_mem_avail_mb() { awk '/MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo 1000; }
read_free_disk_mb() { python3 -c "import os; st=os.statvfs('$FB_HOME/data'); print((st.f_bavail*st.f_frsize)//1048576)" 2>/dev/null || echo 1000; }
read_cpu_cur_khz() { cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || echo 0; }
read_max_soc_c() {
  local max_mc=0 v
  for f in /sys/class/thermal/thermal_zone*/temp; do
    [ -r "$f" ] || continue
    v=$(cat "$f" 2>/dev/null || echo 0)
    [ "$v" -gt "$max_mc" ] 2>/dev/null && max_mc="$v"
  done
  echo $((max_mc / 1000))
}
read_batt_c() { local raw; raw=$(cat /sys/class/power_supply/battery/temp 2>/dev/null || echo 0); echo $((raw / 10)); }
log() { echo "[$(date -Is)] $*" >> "$LOG_FILE"; }

MEM_MB=$(read_mem_avail_mb)
DISK_MB=$(read_free_disk_mb)
SOC_C=$(read_max_soc_c)
BATT_C=$(read_batt_c)
CPU_KHZ=$(read_cpu_cur_khz)
BUNDLE_SHA12="2318265896a1"

record_ledger() {
  local st="$1" notes="${2:-}" loss_flag="${3:-}" acc_flag="${4:-}"
  run_c2 python3 -m frostbite_train.maintenance \
    --db "$STATE_DB" --record-run --status "$st" --started-ts "$STARTED_TS" \
    --model-stage "B2" --model-origin "legacy_data_pt" --bundle-sha12 "$BUNDLE_SHA12" \
    --mem-avail-mb "$MEM_MB" --disk-free-mb "$DISK_MB" --cpu-cur-khz "$CPU_KHZ" \
    --batt-temp-c "$BATT_C" --notes "$notes" $loss_flag $acc_flag >> "$LOG_FILE" 2>&1 || true
}

if [ "$MEM_MB" -lt "$MIN_AVAIL_RAM_MB" ]; then
  log "ABORT preflight: MemAvailable=${MEM_MB}MB < ${MIN_AVAIL_RAM_MB}MB"
  record_ledger "ABORT_RAM" "MemAvailable=${MEM_MB}MB"
  exit 0
fi
if [ "$DISK_MB" -lt "$MIN_FREE_MB" ]; then
  log "ABORT preflight: FreeDisk=${DISK_MB}MB < ${MIN_FREE_MB}MB"
  run_c2 python3 -m frostbite_train.maintenance --db "$STATE_DB" --emergency-gc >> "$LOG_FILE" 2>&1 || true
  record_ledger "ABORT_DISK" "FreeDisk=${DISK_MB}MB"
  exit 0
fi
if [ "$SOC_C" -ge "$MAX_SOC_C" ] || [ "$BATT_C" -ge "$MAX_BATT_C" ]; then
  log "ABORT preflight: Thermal SoC=${SOC_C}C Batt=${BATT_C}C"
  record_ledger "ABORT_THERMAL" "SoC=${SOC_C}C Batt=${BATT_C}C"
  exit 0
fi

run_c2 python3 -m frostbite_evolve.verify_constitution \
  --constitution "$FB_HOME/constitution/constitution.json" \
  --evaluator "$FB_HOME/constitution/eval_sealed.py" \
  --trust-anchor "$FB_HOME/constitution/trust_anchor.json" >> "$LOG_FILE" 2>&1 || {
    log "CRITICAL: Ed25519 constitution verification failed"
    record_ledger "ERROR" "constitution_verify_failed"
    exit 1
  }

run_c2 python3 -m frostbite_train.maintenance \
  --db "$STATE_DB" --checkpoint-truncate --prune-days 30 --probe-media-provider >> "$LOG_FILE" 2>&1

PIPE_OUT=$(run_c2 python3 -m frostbite_train.nightly_pipeline \
  --db "$STATE_DB" --bundle-dir "$FB_HOME/data/bundles" \
  --max-ram-mb 512 --max-soc-c "$MAX_SOC_C" --threads 4 2>&1) || {
    log "ERROR: nightly_pipeline failed: $PIPE_OUT"
    record_ledger "ERROR" "nightly_pipeline_failed"
    exit 1
  }
log "$PIPE_OUT"

run_c2 python3 -m frostbite_train.vision_autonomy_tick \
  --db "$STATE_DB" --bundle-dir "$FB_HOME/data/bundles" \
  --max-ram-mb 512 --max-soc-c "$MAX_SOC_C" --threads 4 >> "$LOG_FILE" 2>&1

TOPIC_OUT=$(run_c2 python3 -m frostbite_train.topic_autonomy_tick \
  --db "$STATE_DB" --model-dir "$FB_HOME/models" 2>&1 || true)
log "$TOPIC_OUT"

run_c2 python3 -m frostbite_train.promote_bundle \
  --bundle-dir "$FB_HOME/data/bundles" --uds "$UDS_SOCK" \
  --parity-tol 0.001 --max-bundle-mb 5.0 --max-p99-ms 35.0 --min-ess-ratio 0.35 >> "$LOG_FILE" 2>&1

run_c2 python3 -m frostbite_evolve.nightly_tick \
  --db "$STATE_DB" --max-trials 12 --max-soc-c "$MAX_SOC_C" >> "$LOG_FILE" 2>&1 || true

FINAL_STATUS="SKIP_MIN_ACTIVITY"
if echo "$PIPE_OUT" | grep -q "TRAINED"; then
  FINAL_STATUS="TRAINED"
  NEW_SHA=$(echo "$PIPE_OUT" | sed -n 's/.*sha256=\([0-9a-f]*\).*/\1/p')
  [ -n "$NEW_SHA" ] && BUNDLE_SHA12="$NEW_SHA"
fi
record_ledger "$FINAL_STATUS" "chosen_quiet_hour=${CHOSEN_QUIET_HOUR:-3} $PIPE_OUT $TOPIC_OUT"
date +%s > "$LAST_RUN_FILE"
log "OK: nightly completed status=$FINAL_STATUS (Mem=${MEM_MB}MB Disk=${DISK_MB}MB CPU=${CPU_KHZ}kHz)"
