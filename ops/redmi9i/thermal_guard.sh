#!/usr/bin/env bash
# Redmi 9i SELinux-Proof Thermal & 40-80% Battery Watchdog.
set -euo pipefail

SOC_TEMP_C="${SOC_TEMP_C:-}"
BAT_TEMP_C="${BAT_TEMP_C:-}"
BAT_CAP="${BAT_CAP:-}"
DRY_RUN="${DRY_RUN:-0}"

read_zone_c() {
  local raw
  for z in /sys/class/thermal/thermal_zone*/temp; do
    if [[ -r "$z" ]]; then
      raw="$(cat "$z" 2>/dev/null || echo 0)"
      if [[ "$raw" -gt 1000 ]]; then echo $((raw / 1000)); return 0; fi
    fi
  done
  if [[ -r /sys/class/power_supply/battery/temp ]]; then
    raw="$(cat /sys/class/power_supply/battery/temp 2>/dev/null || echo 0)"
    if [[ "$raw" -gt 50 ]]; then echo $((raw / 10)); return 0; fi
  fi
  if [[ -n "${FROSTBITE_THERMAL_FILE:-}" && -r "${FROSTBITE_THERMAL_FILE}" ]]; then
    raw="$(cat "${FROSTBITE_THERMAL_FILE}" 2>/dev/null || echo 0)"
    if [[ "$raw" -gt 50 ]]; then echo $((raw / 10)); return 0; fi
  fi
  if command -v termux-battery-status >/dev/null 2>&1; then
    raw="$(timeout 2 termux-battery-status 2>/dev/null | sed -n 's/.*"temperature":[[:space:]]*\([0-9]*\).*/\1/p' | head -n1 || echo 0)"
    if [[ -n "$raw" && "$raw" -gt 0 ]]; then echo "$raw"; return 0; fi
  fi
  echo 0
}

[[ -z "$SOC_TEMP_C" ]] && SOC_TEMP_C="$(read_zone_c)"
if [[ -z "$BAT_TEMP_C" && -n "${FROSTBITE_THERMAL_FILE:-}" && -r "${FROSTBITE_THERMAL_FILE}" ]]; then
  _bt="$(cat "${FROSTBITE_THERMAL_FILE}" 2>/dev/null || echo 0)"
  BAT_TEMP_C=$((_bt / 10))
fi
if [[ -z "$BAT_TEMP_C" && -r /sys/class/power_supply/battery/temp ]]; then
  _bt="$(cat /sys/class/power_supply/battery/temp 2>/dev/null || echo 0)"
  BAT_TEMP_C=$((_bt / 10))
fi
[[ -z "$BAT_TEMP_C" ]] && BAT_TEMP_C=0
if [[ -z "$BAT_CAP" && -r /sys/class/power_supply/battery/capacity ]]; then
  BAT_CAP="$(cat /sys/class/power_supply/battery/capacity 2>/dev/null || echo 65)"
fi
[[ -z "$BAT_CAP" ]] && BAT_CAP=65

CPU_CUR_KHZ="${CPU_KHZ:-0}"
if [[ "$CPU_CUR_KHZ" -eq 0 && -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq ]]; then
  CPU_CUR_KHZ="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || echo 0)"
fi
C2_ACTIVE=0
if pgrep -f "media_worker\.py|nightly_pipeline\.py" >/dev/null 2>&1; then
  C2_ACTIVE=1
elif [[ -r /proc/loadavg ]]; then
  _l1="$(awk '{print int($1*10)}' /proc/loadavg 2>/dev/null || echo 0)"
  [[ "$_l1" -gt 20 ]] && C2_ACTIVE=1
fi

ACTION="NORMAL"
EF_SEARCH=64
if [[ "$SOC_TEMP_C" -ge 62 || "$BAT_TEMP_C" -ge 46 ]]; then
  ACTION="THERMAL_SURVIVAL"
  EF_SEARCH=16
elif [[ "$SOC_TEMP_C" -ge 52 || "$BAT_TEMP_C" -ge 42 || ( "$CPU_CUR_KHZ" -gt 0 && "$CPU_CUR_KHZ" -lt 1700000 && "$C2_ACTIVE" -eq 1 ) ]]; then
  ACTION="THERMAL_PAUSE_TRAIN"
  EF_SEARCH=32
fi

if [[ "$DRY_RUN" != "1" ]]; then
  if [[ "$ACTION" != "NORMAL" ]]; then
    pkill -STOP -f "media_worker\.py|nightly_pipeline\.py" 2>/dev/null || true
  else
    pkill -CONT -f "media_worker\.py|nightly_pipeline\.py" 2>/dev/null || true
  fi
fi

CHARGE_STATE="OK"
if [[ "$BAT_CAP" -ge 80 ]]; then
  CHARGE_STATE="STOP_CHARGE"
elif [[ "$BAT_CAP" -le 40 ]]; then
  CHARGE_STATE="START_CHARGE"
fi

echo "action=$ACTION ef_search=$EF_SEARCH soc_c=$SOC_TEMP_C bat_c=$BAT_TEMP_C cpu_khz=$CPU_CUR_KHZ charge=$CHARGE_STATE dry_run=$DRY_RUN"
