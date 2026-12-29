# 01. Hexagonal IPC Contract (`cool-bohr` <-> `frostbite`)

## Transport
- **Primary:** Unix Domain Socket `SOCK_STREAM` at `/data/data/com.termux/files/usr/tmp/frostbite.sock` (`chmod 0600`). On startup, probe with non-blocking `connect()`; if `ECONNREFUSED`, atomically `unlink()` stale socket and rebind.
- **Fallback:** `127.0.0.1:18443` with `X-Frostbite-HMAC: sha256=<hex>` over `timestamp || method || path || body`.
- **Protocol:** HTTP/1.1 keep-alive (`Content-Type: application/json` or `application/msgpack`).

## Endpoints
1. `POST /v1/rank` (25 ms soft / 40 ms hard timeout, payload `<= 1.5 KB`):
   - Request: `{request_id, user_id, session_id, limit: 20, cursor_token?, candidate_hint_ids?, context: {ts_ms, tz_offset, viewport_class, filter_flags}}`
   - Response: `{request_id, model_version, space_version_id, snapshot_id, next_cursor, items: [{post_id, score, slot_type: "exploit"|"novelty"|"bridge", propensity, reason_code}], degraded: bool, latency_ms}`
2. `POST /v1/events/batch` (202 Accepted, O(1) lock-free ring enqueue):
   - Request: `{batch_id, events: [{event_id, user_id, post_id, author_id, event_type, dwell_ms, position, propensity, client_ts_ms, server_ts_ms, watch_ms?, duration_ms?, replay_count?, audio_muted?}]}`
3. `POST /v1/items/upsert` & `DELETE /v1/items/{post_id}`:
   - Upserts sanitized metadata/text/media thumbnail ref; `DELETE` sets O(1) tombstone bitset + SQLite tombstone + deletes from `vision_distill_pool`.
4. `DELETE /v1/users/{user_id}`:
   - Purges `u_slow`, `u_fast`, session LRU, replay buffer rows, `vision_distill_pool`, and SQLite user records within 60 s.
5. `GET /v1/health`:
   - `{status, active_model_version, space_version_id, ram_mb, cpu_temp_c, ring_fill_pct, sqlite_free_mb, circuit_hint}`

## Circuit Breaker & Pagination Snapshot
- `CLOSED -> OPEN` if 5 consecutive errors/timeouts `> 40 ms` OR error rate `> 15%` over 20 requests. `OPEN -> HALF_OPEN` after 10 s (`CLOCK_MONOTONIC`); 3 consecutive successes -> `CLOSED`.
- Page 1 (`cursor_token == null`) caches top-100 IDs in LRU keyed by `snapshot_id` (TTL 180 s, `CLOCK_MONOTONIC`); subsequent pages slice deterministically and filter live tombstones.
