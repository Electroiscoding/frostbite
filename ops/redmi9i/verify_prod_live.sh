#!/usr/bin/env bash
# Single repeatable 5-layer live production smoke probe for Frostbite on Redmi 9i.
set -euo pipefail

BASE_URL="${FROSTBITE_PUBLIC_URL:-https://phone-whisper-server.pages.dev}"
ADB_DEV="${ADB_DEV:-192.168.29.2:5555}"
CANARY_ID="canary_probe_$(date +%s)"
FAIL=0

echo "=== Frostbite Live Production Verification ($BASE_URL) ==="

BEFORE_JSON="$(curl -sf --max-time 10 "$BASE_URL/v1/frostbite/proof")"
echo "PROOF_BEFORE=$BEFORE_JSON"
INV_BEFORE="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('frost_rank_invocations_total',0))" "$BEFORE_JSON")"
ING_BEFORE="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('events_ingested_total',0))" "$BEFORE_JSON")"
FLS_BEFORE="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('events_sqlite_flushed_total',0))" "$BEFORE_JSON")"

HDR_FILE="$(mktemp)"
RANK_BODY="$(curl -sS -D "$HDR_FILE" --max-time 10 -X POST -H "Content-Type: application/json" \
  -d "{\"request_id\":\"$CANARY_ID\",\"user_id\":\"probe_user\",\"limit\":10,\"context\":{\"bypass_cache\":1}}" \
  "$BASE_URL/v1/recommend")"
HTTP_RANK="$(head -n1 "$HDR_FILE" | awk '{print $2}')"
echo "RANK_HTTP=$HTTP_RANK"
grep -iE "^(x-frostbite-|access-control-expose-headers)" "$HDR_FILE" || true

check_hdr() {
  local name="$1" expected="$2"
  local val
  val="$(grep -i "^${name}:" "$HDR_FILE" | head -n1 | cut -d: -f2- | tr -d '\r' | xargs || true)"
  if [[ "$val" == *"$expected"* ]]; then
    echo "PASS header $name=$val"
  else
    echo "FAIL header $name='$val' (expected *$expected*)"
    FAIL=1
  fi
}

[[ "$HTTP_RANK" == "200" ]] || FAIL=1
check_hdr "x-frostbite-engine" "cpp-uds-v1"
check_hdr "x-frostbite-fallback" "0"
check_hdr "x-frostbite-model" "legacy_data_pt"
check_hdr "x-frostbite-rank-mlp" "1"
PROOF_VAL="$(grep -i "^x-frostbite-proof:" "$HDR_FILE" | head -n1 | cut -d: -f2- | tr -d '\r' | xargs || true)"
if [[ "${#PROOF_VAL}" -eq 8 ]]; then
  echo "PASS header x-frostbite-proof=$PROOF_VAL"
else
  echo "FAIL header x-frostbite-proof='$PROOF_VAL'"
  FAIL=1
fi
rm -f "$HDR_FILE"

EV_CODE="$(curl -s -o /dev/null -w "%{http_code}" --max-time 10 -X POST -H "Content-Type: application/json" \
  -d "{\"batch_id\":\"probe\",\"events\":[{\"event_id\":\"$CANARY_ID\",\"user_id\":\"probe_user\",\"post_id\":\"p-0\",\"author_id\":\"a-0\",\"event_type\":\"save\",\"client_ts_ms\":$(date +%s000)}]}" \
  "$BASE_URL/v1/events/batch")"
if [[ "$EV_CODE" == "202" ]]; then
  echo "PASS events/batch HTTP=$EV_CODE"
else
  echo "FAIL events/batch HTTP=$EV_CODE (expected 202)"
  FAIL=1
fi

sleep 7
AFTER_JSON="$(curl -sf --max-time 10 "$BASE_URL/v1/frostbite/proof")"
echo "PROOF_AFTER=$AFTER_JSON"
INV_AFTER="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('frost_rank_invocations_total',0))" "$AFTER_JSON")"
ING_AFTER="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('events_ingested_total',0))" "$AFTER_JSON")"
FLS_AFTER="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('events_sqlite_flushed_total',0))" "$AFTER_JSON")"
echo "COUNTERS: frost_rank_invocations $INV_BEFORE->$INV_AFTER | events_ingested $ING_BEFORE->$ING_AFTER | sqlite_flushed $FLS_BEFORE->$FLS_AFTER"

[[ "$INV_AFTER" -gt "$INV_BEFORE" ]] && echo "PASS frost_rank_invocations increased" || { echo "FAIL frost_rank_invocations did not increase"; FAIL=1; }
[[ "$ING_AFTER" -gt "$ING_BEFORE" ]] && echo "PASS events_ingested increased" || { echo "FAIL events_ingested did not increase"; FAIL=1; }
[[ "$FLS_AFTER" -gt "$FLS_BEFORE" ]] && echo "PASS events_sqlite_flushed increased" || { echo "FAIL events_sqlite_flushed did not increase"; FAIL=1; }

if [[ "$FAIL" -eq 0 ]]; then
  echo "PROD_LIVE_OK"
  exit 0
else
  echo "PROD_LIVE_FAIL"
  exit 1
fi
