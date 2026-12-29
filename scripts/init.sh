#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[init.sh] Verifying dual-repo isolation and toolchain..."
python3 - <<'PY'
import json, subprocess, sys

# 1. Verify guard_cool_bohr.py fails closed on unauthorized cool-bohr writes
res = subprocess.run(
    [sys.executable, "./scripts/guard_cool_bohr.py"],
    input=json.dumps({"toolName": "write_file", "toolInput": {"path": "../cool-bohr/phone-whisper-server/gateway.py"}}),
    capture_output=True, text=True, check=True
)
out = json.loads(res.stdout.strip())
assert out.get("decision") == "deny", f"Expected deny, got {out}"

# 2. Verify constitution files are also denied
res2 = subprocess.run(
    [sys.executable, "./scripts/guard_cool_bohr.py"],
    input=json.dumps({"toolName": "edit_file", "toolInput": {"path": "constitution/constitution.json"}}),
    capture_output=True, text=True, check=True
)
out2 = json.loads(res2.stdout.strip())
assert out2.get("decision") == "deny", f"Expected deny for constitution, got {out2}"

# 3. Verify feature_list.json schema
with open("feature_list.json", "r", encoding="utf-8") as f:
    feats = json.load(f)
assert isinstance(feats, list) and len(feats) >= 80, f"Expected >= 80 features, got {len(feats)}"
print(f"[init.sh] OK: guard_cool_bohr verified; {len(feats)} features tracked in feature_list.json")
PY

for tool in g++ python3; do
  command -v "$tool" >/dev/null || { echo "[init.sh] MISSING required tool: $tool"; exit 1; }
done

echo "[init.sh] All baseline Phase-0 checks passed."
