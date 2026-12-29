#!/usr/bin/env bash
# Single repeatable 5-layer live production smoke probe for Frostbite on Redmi 9i (real Firestore-style IDs).
set -euo pipefail

BASE_URL="${FROSTBITE_PUBLIC_URL:-https://phone-whisper-server.pages.dev}"
TS_NOW="$(date +%s)"
CANARY_ID="canary_probe_${TS_NOW}"
FAIL=0

echo "=== Frostbite Live Production Verification ($BASE_URL) ==="

BEFORE_JSON="$(curl -sf --max-time 10 "$BASE_URL/v1/frostbite/proof")"
echo "PROOF_BEFORE=$BEFORE_JSON"
INV_BEFORE="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('frost_rank_invocations_total',0))" "$BEFORE_JSON")"
ING_BEFORE="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('events_ingested_total',0))" "$BEFORE_JSON")"
FLS_BEFORE="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('events_sqlite_flushed_total',0))" "$BEFORE_JSON")"

REQ_JSON="$(python3 -c "
import json
posts = [{'id': f'fs_canary_${TS_NOW}_{i}', 'author': f'builder_{i}@netuark.dev', 'text': f'Swades hackathon build log #{i} on ARMv8l edge inference', 'timestamp': ${TS_NOW}000 + i} for i in range(20)]
print(json.dumps({'request_id': '$CANARY_ID', 'user_id': 'probe_user', 'n': 20, 'posts': posts, 'context': {'bypass_cache': 1}}))
")"

HDR_FILE="$(mktemp)"
RANK_BODY="$(curl -sS -D "$HDR_FILE" --max-time 10 -X POST -H "Content-Type: application/json" -d "$REQ_JSON" "$BASE_URL/v1/recommend")"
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
[[ "${#PROOF_VAL}" -eq 8 ]] && echo "PASS header x-frostbite-proof=$PROOF_VAL" || { echo "FAIL header x-frostbite-proof='$PROOF_VAL'"; FAIL=1; }
rm -f "$HDR_FILE"

MATCH_RES="$(python3 -c "
import json, sys
d = json.loads(sys.argv[1])
items = d.get('items') or d.get('posts') or []
ids = [str(x.get('id') or x.get('post_id') or '') for x in items]
expected = {f'fs_canary_${TS_NOW}_{i}' for i in range(20)}
matched = [i for i in ids if i in expected]
dummy = [i for i in ids if i.startswith('p-')]
print(f'MATCHED={len(matched)}/20 DUMMY_LEAK={len(dummy)}')
sys.exit(0 if len(matched) == 20 and len(dummy) == 0 else 1)
" "$RANK_BODY")" || FAIL=1
echo "MATCH_CHECK: $MATCH_RES"

EV_CODE="$(curl -s -o /dev/null -w "%{http_code}" --max-time 10 -X POST -H "Content-Type: application/json" \
  -d "{\"batch_id\":\"probe\",\"events\":[{\"event_id\":\"$CANARY_ID\",\"user_id\":\"probe_user\",\"post_id\":\"fs_canary_${TS_NOW}_0\",\"author_id\":\"builder_0@netuark.dev\",\"event_type\":\"save\",\"client_ts_ms\":$(date +%s000)}]}" \
  "$BASE_URL/v1/events/batch")"
[[ "$EV_CODE" == "202" ]] && echo "PASS events/batch HTTP=$EV_CODE" || { echo "FAIL events/batch HTTP=$EV_CODE"; FAIL=1; }

sleep 7
AFTER_JSON="$(curl -sf --max-time 10 "$BASE_URL/v1/frostbite/proof")"
echo "PROOF_AFTER=$AFTER_JSON"
INV_AFTER="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('frost_rank_invocations_total',0))" "$AFTER_JSON")"
ING_AFTER="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('events_ingested_total',0))" "$AFTER_JSON")"
FLS_AFTER="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('events_sqlite_flushed_total',0))" "$AFTER_JSON")"
echo "COUNTERS: frost_rank_invocations $INV_BEFORE->$INV_AFTER | events_ingested $ING_BEFORE->$ING_AFTER | sqlite_flushed $FLS_BEFORE->$FLS_AFTER"

[[ "$INV_AFTER" -gt "$INV_BEFORE" ]] && echo "PASS frost_rank_invocations increased" || { echo "FAIL frost_rank_invocations"; FAIL=1; }
[[ "$ING_AFTER" -gt "$ING_BEFORE" ]] && echo "PASS events_ingested increased" || { echo "FAIL events_ingested"; FAIL=1; }
[[ "$FLS_AFTER" -gt "$FLS_BEFORE" ]] && echo "PASS events_sqlite_flushed increased" || { echo "FAIL events_sqlite_flushed"; FAIL=1; }

if [[ "$FAIL" -eq 0 ]]; then
  echo "PROD_LIVE_OK"
  exit 0
else
  echo "PROD_LIVE_FAIL"
  exit 1
fi
