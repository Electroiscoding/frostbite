"""CLI SQLite WAL maintenance & 30-day retention pruner for run_nightly.sh."""
from __future__ import annotations
import argparse, os, sqlite3, sys, time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--checkpoint-truncate", action="store_true")
    ap.add_argument("--prune-days", type=int, default=30)
    ap.add_argument("--probe-media-provider", action="store_true")
    ap.add_argument("--emergency-gc", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(args.db):
        print(f"maintenance: db not yet created ({args.db}), skipping")
        return 0
    con = sqlite3.connect(args.db, timeout=5.0)
    con.execute("PRAGMA busy_timeout = 5000;")
    cutoff_ms = int((time.time() - (7 if args.emergency_gc else args.prune_days) * 86400) * 1000)
    con.execute("DELETE FROM events WHERE server_ts_ms < ?", (cutoff_ms,))
    con.commit()
    if args.checkpoint_truncate:
        try:
            con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except sqlite3.OperationalError:
            con.execute("PRAGMA wal_checkpoint(PASSIVE);")
    cnt = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    con.close()
    print(f"maintenance: OK (events_remaining={cnt})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
