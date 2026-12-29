import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_core.storage import SingleWriterFlusher, TelemetryRingBuffer, open_frostbite_db


def test_ring_buffer_priority_shedding(tmp_path):
    # Capacity = 500 events
    ring = TelemetryRingBuffer(max_bytes=500 * 256, avg_event_bytes=256)
    assert ring.max_events == 500

    # Flood 1,000 mixed events: 200 high-priority (save/report) + 800 impressions
    for i in range(1000):
        ev_type = "save" if i < 150 else ("report" if i < 200 else "impression")
        ring.push(
            {
                "event_id": f"mix_{i}",
                "user_id": "u1",
                "post_id": f"p_{i}",
                "event_type": ev_type,
                "client_ts_ms": i,
                "server_ts_ms": i,
            }
        )

    assert ring.ring_dropped_total == 500
    batch = ring.drain_batch(max_items=600)
    high_cnt = sum(1 for e in batch if e["event_type"] in ("save", "report"))
    assert high_cnt == 200, f"Expected 100% retention of save/report events, got {high_cnt}"


def test_flusher_idempotent_dedup(tmp_path):
    db_path = str(tmp_path / "dedup.db")
    ring = TelemetryRingBuffer(max_bytes=1024 * 256)
    for _ in range(3):
        ring.push({"event_id": "dup_1", "user_id": "u1", "post_id": "p1", "event_type": "save", "client_ts_ms": 1})
    flusher = SingleWriterFlusher(db_path, ring)
    flusher.flush_once()
    flusher.stop()

    conn = open_frostbite_db(db_path, init_schema=False)
    cnt = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    conn.close()
    assert cnt == 1
