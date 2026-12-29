"""SQLite WAL hardening, ENOSPC guard, and priority-shedding MPSC telemetry ring buffer."""
from __future__ import annotations

import collections
import json
import os
import sqlite3
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

MIN_FREE_DISK_BYTES = 67_108_864  # 64 MiB
HIGH_PRIORITY_EVENTS = frozenset({"save", "reply", "share", "hide", "report"})

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    post_id TEXT NOT NULL,
    author_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    dwell_ms INTEGER DEFAULT 0,
    position INTEGER DEFAULT 0,
    propensity REAL DEFAULT 1.0,
    client_ts_ms INTEGER NOT NULL,
    server_ts_ms INTEGER NOT NULL,
    watch_ms INTEGER DEFAULT 0,
    duration_ms INTEGER DEFAULT 0,
    replay_count INTEGER DEFAULT 0,
    audio_muted INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_user_ts ON events(user_id, server_ts_ms);
CREATE INDEX IF NOT EXISTS idx_events_post_ts ON events(post_id, server_ts_ms);

CREATE TABLE IF NOT EXISTS users_memory (
    user_id TEXT PRIMARY KEY,
    u_slow BLOB NOT NULL,
    u_fast BLOB NOT NULL,
    e_pivot REAL NOT NULL DEFAULT 0.0,
    last_ts_ms INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS items (
    post_id TEXT PRIMARY KEY,
    author_id TEXT NOT NULL,
    cluster_id INTEGER DEFAULT 0,
    simhash64 INTEGER DEFAULT 0,
    space_version_id INTEGER NOT NULL DEFAULT 1,
    vec_int8 BLOB,
    created_ts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS item_tombstones (
    post_id TEXT PRIMARY KEY,
    deleted_ts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS item_media_features (
    post_id TEXT PRIMARY KEY,
    media_type TEXT NOT NULL,
    duration_ms INTEGER,
    phash_primary INTEGER,
    phash_secondary INTEGER,
    phash_tertiary INTEGER,
    media_status TEXT NOT NULL,
    canonical_json TEXT,
    audio_transcript_hash TEXT,
    visual_style_id INTEGER DEFAULT 9,
    arousal_cue_id INTEGER DEFAULT 5,
    bait_flag INTEGER DEFAULT 0,
    encoder_source TEXT,
    tokens_used INTEGER DEFAULT 0,
    attempts INTEGER DEFAULT 0,
    next_retry_ts INTEGER,
    updated_ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_media_retry ON item_media_features(media_status, next_retry_ts);
CREATE INDEX IF NOT EXISTS idx_media_phash ON item_media_features(phash_primary);

CREATE TABLE IF NOT EXISTS media_hash_cache (
    phash_primary INTEGER PRIMARY KEY,
    sha256_hex TEXT NOT NULL,
    canonical_json TEXT NOT NULL,
    hit_count INTEGER DEFAULT 1,
    last_hit_ts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS vision_distill_pool (
    post_id TEXT PRIMARY KEY,
    phash_primary INTEGER NOT NULL,
    thumb_blob BLOB NOT NULL,
    canonical_json TEXT NOT NULL,
    has_ocr_text INTEGER NOT NULL,
    visual_style_id INTEGER NOT NULL,
    arousal_cue_id INTEGER NOT NULL,
    bait_flag INTEGER NOT NULL,
    teacher_model TEXT NOT NULL,
    split_bucket TEXT NOT NULL,
    co_engage_group INTEGER DEFAULT 0,
    created_ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vdp_style ON vision_distill_pool(visual_style_id, split_bucket);

CREATE TABLE IF NOT EXISTS vision_router_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    state TEXT NOT NULL,
    active_bundle_version INTEGER DEFAULT 0,
    groq_active_days INTEGER DEFAULT 0,
    groq_consecutive_dead_days INTEGER DEFAULT 0,
    last_transition_ts INTEGER NOT NULL,
    consecutive_failures INTEGER DEFAULT 0,
    notes TEXT DEFAULT ''
);
"""


class DiskLowError(RuntimeError):
    """Raised when free disk drops below the 64 MiB safety floor (HTTP 507)."""


def check_free_disk_bytes(target_path: str, min_bytes: int = MIN_FREE_DISK_BYTES) -> int:
    probe_dir = os.path.dirname(os.path.abspath(target_path)) or "."
    os.makedirs(probe_dir, exist_ok=True)
    st = os.statvfs(probe_dir)
    free_b = int(st.f_bavail) * int(st.f_frsize)
    if free_b < min_bytes:
        raise DiskLowError(f"ENOSPC floor breached: {free_b} < {min_bytes} bytes")
    return free_b


def open_frostbite_db(
    db_path: str,
    audit_mode: bool = False,
    init_schema: bool = True,
) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(db_path)) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row

    expected_sync = 2 if audit_mode else 1  # FULL=2, NORMAL=1
    conn.execute("PRAGMA page_size = 4096;")
    jm = conn.execute("PRAGMA journal_mode = WAL;").fetchone()[0]
    if str(jm).lower() != "wal":
        raise RuntimeError(f"SQLite journal_mode read-back failed: {jm!r}")

    conn.execute(f"PRAGMA synchronous = {'FULL' if audit_mode else 'NORMAL'};")
    sync_val = int(conn.execute("PRAGMA synchronous;").fetchone()[0])
    if sync_val != expected_sync:
        raise RuntimeError(f"SQLite synchronous read-back failed: {sync_val} != {expected_sync}")

    conn.execute("PRAGMA wal_autocheckpoint = 256;")
    conn.execute("PRAGMA journal_size_limit = -1;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA mmap_size = 33554432;")
    conn.execute("PRAGMA cache_size = -8000;")
    conn.execute("PRAGMA foreign_keys = ON;")

    fk_val = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
    if fk_val != 1:
        raise RuntimeError(f"SQLite foreign_keys read-back failed: {fk_val}")

    if init_schema:
        conn.executescript(SCHEMA_SQL)
    return conn


class TelemetryRingBuffer:
    """Bounded MPSC buffer with priority shedding (impressions shed before System-2 events)."""

    def __init__(self, max_bytes: int = 16 * 1024 * 1024, avg_event_bytes: int = 256) -> None:
        self.max_events = max(16, max_bytes // max(64, avg_event_bytes))
        self._lock = threading.Lock()
        self._low_q: Deque[Dict[str, Any]] = collections.deque()
        self._high_q: Deque[Dict[str, Any]] = collections.deque()
        self.ring_dropped_total = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._low_q) + len(self._high_q)

    def push(self, event: Dict[str, Any]) -> bool:
        ev_type = str(event.get("event_type") or "impression").lower()
        is_high = ev_type in HIGH_PRIORITY_EVENTS
        with self._lock:
            total = len(self._low_q) + len(self._high_q)
            if total >= self.max_events:
                if self._low_q:
                    self._low_q.popleft()
                    self.ring_dropped_total += 1
                elif not is_high:
                    self.ring_dropped_total += 1
                    return False
                else:
                    # Shed oldest high-priority only when 100% full of high-priority
                    self._high_q.popleft()
                    self.ring_dropped_total += 1
            if is_high:
                self._high_q.append(event)
            else:
                self._low_q.append(event)
            return True

    def drain_batch(self, max_items: int = 512) -> List[Dict[str, Any]]:
        batch: List[Dict[str, Any]] = []
        with self._lock:
            while self._high_q and len(batch) < max_items:
                batch.append(self._high_q.popleft())
            while self._low_q and len(batch) < max_items:
                batch.append(self._low_q.popleft())
        return batch


class SingleWriterFlusher:
    """Single-writer background thread draining TelemetryRingBuffer into SQLite WAL."""

    def __init__(
        self,
        db_path: str,
        ring: TelemetryRingBuffer,
        flush_interval_sec: float = 5.0,
        batch_size: int = 512,
        min_free_bytes: int = MIN_FREE_DISK_BYTES,
    ) -> None:
        self.db_path = db_path
        self.ring = ring
        self.flush_interval_sec = flush_interval_sec
        self.batch_size = batch_size
        self.min_free_bytes = min_free_bytes
        self._conn = open_frostbite_db(db_path, audit_mode=False, init_schema=True)
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.flushed_total = 0

    def flush_once(self) -> int:
        batch = self.ring.drain_batch(self.batch_size)
        if not batch:
            return 0
        check_free_disk_bytes(self.db_path, self.min_free_bytes)
        rows = [
            (
                str(e["event_id"]),
                str(e["user_id"]),
                str(e["post_id"]),
                str(e.get("author_id") or ""),
                str(e.get("event_type") or "impression"),
                int(e.get("dwell_ms") or 0),
                int(e.get("position") or 0),
                float(e.get("propensity") or 1.0),
                int(e.get("client_ts_ms") or 0),
                int(e.get("server_ts_ms") or int(time.time() * 1000)),
                int(e.get("watch_ms") or 0),
                int(e.get("duration_ms") or 0),
                int(e.get("replay_count") or 0),
                int(bool(e.get("audio_muted", False))),
            )
            for e in batch
        ]
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._conn.executemany(
                """INSERT OR IGNORE INTO events (
                    event_id, user_id, post_id, author_id, event_type,
                    dwell_ms, position, propensity, client_ts_ms, server_ts_ms,
                    watch_ms, duration_ms, replay_count, audio_muted
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise
        self.flushed_total += len(rows)
        return len(rows)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="fb-sqlite-writer")
        self._thread.start()

    def _loop(self) -> None:
        last_ckpt = time.monotonic()
        while not self._stop_evt.is_set():
            try:
                if len(self.ring) >= self.batch_size:
                    self.flush_once()
                elif self._stop_evt.wait(self.flush_interval_sec):
                    break
                else:
                    self.flush_once()
                if time.monotonic() - last_ckpt >= 60.0:
                    self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
                    last_ckpt = time.monotonic()
            except Exception:
                time.sleep(0.1)

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        while len(self.ring) > 0:
            self.flush_once()
        self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
        self._conn.close()
