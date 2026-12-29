import os
import sys
import threading
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_core.storage import (
    SingleWriterFlusher,
    TelemetryRingBuffer,
    open_frostbite_db,
)


def test_pragma_readback(tmp_path):
    db_path = str(tmp_path / "frostbite.db")
    conn = open_frostbite_db(db_path, audit_mode=False)
    assert conn.execute("PRAGMA journal_mode;").fetchone()[0].lower() == "wal"
    assert int(conn.execute("PRAGMA synchronous;").fetchone()[0]) == 1
    assert int(conn.execute("PRAGMA page_size;").fetchone()[0]) == 4096
    assert int(conn.execute("PRAGMA wal_autocheckpoint;").fetchone()[0]) == 256
    assert int(conn.execute("PRAGMA foreign_keys;").fetchone()[0]) == 1
    conn.close()

    audit_path = str(tmp_path / "constitution_audit.db")
    aconn = open_frostbite_db(audit_path, audit_mode=True)
    assert int(aconn.execute("PRAGMA synchronous;").fetchone()[0]) == 2
    aconn.close()


def test_contention_single_writer_20_readers(tmp_path):
    db_path = str(tmp_path / "contention.db")
    ring = TelemetryRingBuffer(max_bytes=2 * 1024 * 1024)
    flusher = SingleWriterFlusher(db_path, ring, flush_interval_sec=0.05, batch_size=128)
    flusher.start()

    errors = []
    stop_readers = threading.Event()

    def reader_worker(idx):
        rconn = open_frostbite_db(db_path, audit_mode=False, init_schema=False)
        try:
            while not stop_readers.is_set():
                rconn.execute("SELECT COUNT(*) FROM events").fetchone()
                time.sleep(0.005)
        except Exception as exc:
            errors.append(f"reader-{idx}: {exc}")
        finally:
            rconn.close()

    readers = [threading.Thread(target=reader_worker, args=(i,)) for i in range(20)]
    for t in readers:
        t.start()

    for i in range(1500):
        ring.push(
            {
                "event_id": f"ev_{i}",
                "user_id": f"u_{i % 20}",
                "post_id": f"p_{i % 50}",
                "author_id": "a_1",
                "event_type": "save" if i % 10 == 0 else "impression",
                "dwell_ms": 4200,
                "client_ts_ms": 1700000000000 + i,
                "server_ts_ms": 1700000000000 + i,
            }
        )

    time.sleep(0.25)
    stop_readers.set()
    for t in readers:
        t.join(timeout=3.0)
    flusher.stop()

    assert not errors, f"Unexpected SQLite contention errors: {errors}"

    vconn = open_frostbite_db(db_path, init_schema=False)
    cnt = vconn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    vconn.close()
    assert cnt == 1500
    wal_path = db_path + "-wal"
    if os.path.exists(wal_path):
        assert os.path.getsize(wal_path) <= 2 * 1024 * 1024
