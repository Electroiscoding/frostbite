---
trigger: model_decision
description: Use when analyzing cool-bohr, designing or implementing the Hexagonal API boundary, Unix Domain Socket IPC, Circuit Breaker, transactional outbox, feed pagination snapshots, or graceful fallback between cool-bohr and Frostbite.
---

# HEXAGONAL LOOSE-COUPLING CONTRACT (`cool-bohr` <-> `frostbite`)

## 1. Zero-Corruption Architectural Boundary
- `cool-bohr` owns authentication, user/post persistence, media storage, external HTTP/TLS ingress, and legacy feed fallback.
- `frostbite` owns ranking, embeddings, HNSW vector index, social-graph trust, user dual-memory state, and autonomous model evolution.
- **ZERO shared database writes:** Frostbite NEVER writes to `cool-bohr`'s database. Data flows strictly via versioned HTTP/1.1 + JSON/MessagePack over a local Unix Domain Socket (`unix:///data/data/com.termux/files/usr/tmp/frostbite.sock`, mode `0600`) or loopback fallback (`127.0.0.1:18443` with mandatory `X-Frostbite-HMAC` SHA-256 auth if UDS is unavailable).
- **Zero hard startup dependency:** `cool-bohr` MUST boot and serve traffic normally even if Frostbite is completely offline.

## 2. Exact Versioned IPC Endpoints (`v1`)
- **`POST /v1/rank`** (Hot Path — Budget: 25 ms soft / 40 ms hard timeout):
  - Request: `{request_id, user_id, session_id, limit: 20, cursor_token, candidate_hint_ids?, context: {ts_ms, tz_offset, viewport_class, filter_flags}}`.
  - Response: `{request_id, model_version, snapshot_id, next_cursor, items: [{post_id, score, slot_type: "exploit"|"novelty"|"bridge", propensity, reason_code}], degraded: bool, latency_ms}`.
  - Compact payload target: `<= 1.5 KB` (IDs + scores + metadata only; `cool-bohr` hydrates post bodies locally).
- **`POST /v1/events/batch`** (Async Outbox Relay — Fire-and-forget with `Idempotency-Key`):
  - Request: `{batch_id, events: [{event_id, user_id, post_id, author_id, event_type: "impression"|"dwell"|"like"|"save"|"reply"|"share"|"hide"|"report", dwell_ms, position, propensity, client_ts_ms, server_ts_ms, watch_ms?, duration_ms?, replay_count?, audio_muted?}]}`.
  - Deduplicated via `event_id` Bloom/SQLite key; returns `202 Accepted` after O(1) enqueue into Frostbite's lock-free ring buffer.
- **`POST /v1/items/upsert` & `DELETE /v1/items/{post_id}`** (Nearline Content & Tombstone Sync):
  - Pushes newly created/edited post metadata & sanitized text for async `Frost-Text` + `Frost-Retrieve` indexing on Cluster 2, or tombstones deleted/moderated posts immediately across cache + HNSW + SQLite + `vision_distill_pool`.
- **`DELETE /v1/users/{user_id}`** (Right-to-be-Forgotten Purge):
  - Wipes `u_slow`, `u_fast`, session cache, replay buffer rows, `vision_distill_pool`, and user rows from Frostbite SQLite within 60 s.
- **`GET /v1/health`**: Returns `{status, active_model_version, ram_mb, cpu_temp_c, ring_fill_pct, sqlite_free_mb, circuit_hint}`.

## 3. Circuit Breaker, Transactional Outbox & Cursor Stability
- **Circuit Breaker inside `cool-bohr` Adapter:**
  - States: `CLOSED` -> `OPEN` (trips if 5 consecutive errors/timeouts `> 40 ms` OR error rate `> 15%` over 20 requests) -> `HALF_OPEN` (probes 1 request after 10 s cooldown; 3 consecutive successes close breaker).
  - While `OPEN`, `cool-bohr` executes its existing native feed query in `< 1 ms` with ZERO user-visible errors.
- **Dual-Write Elimination:** `cool-bohr` writes user actions to its own DB + a lightweight outbox queue (or non-blocking async batcher with bounded retry + jitter + drop-oldest overflow cap so `cool-bohr` never blocks or OOMs if Frostbite is down).
- **Immutable Pagination Snapshot:** On page 1 (`cursor_token == null`), Frostbite computes top-100 ranked IDs, stores an LRU snapshot keyed by `snapshot_id` (TTL 180 s), and serves slices `[0:20]`, `[20:40]`, etc., filtering out any newly tombstoned post IDs on read—preventing duplicate or skipped posts when dynamic scores shift mid-scroll.
