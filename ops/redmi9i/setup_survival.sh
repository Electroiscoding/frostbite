#!/usr/bin/env bash
# Redmi 9i Termux 24/7 server survival hardening (non-root safe).
set -euo pipefail

PREFIX_DIR="${PREFIX:-/data/data/com.termux/files/usr}"
FROSTBITE_HOME="${FROSTBITE_HOME:-$HOME/frostbite}"

if [[ "$FROSTBITE_HOME" == /sdcard* ]] || [[ "$FROSTBITE_HOME" == /storage/* ]]; then
  echo "ERROR: W^X violation — never store executables or SQLite DB on /sdcard" >&2
  exit 1
fi

mkdir -p "$FROSTBITE_HOME/data" "$FROSTBITE_HOME/models" "$FROSTBITE_HOME/logs" "$PREFIX_DIR/tmp"
chmod 700 "$FROSTBITE_HOME/data"

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock || true
fi

if command -v adb >/dev/null 2>&1; then
  adb shell "device_config put activity_manager max_phantom_processes 2147483647" || true
fi

echo "setup_survival: OK (frostbite_home=$FROSTBITE_HOME)"
