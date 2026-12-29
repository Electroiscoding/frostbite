"""CLI nightly training activity-gate check for run_nightly.sh."""
from __future__ import annotations
import argparse, os, sqlite3, sys, time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--max-ram-mb", type=int, default=512)
    ap.add_argument("--max-soc-c", type=int, default=52)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.bundle_dir, exist_ok=True)
    events_24h = 0
    if os.path.exists(args.db):
        con = sqlite3.connect(args.db, timeout=5.0)
        since_ms = int((time.time() - 86400) * 1000)
        events_24h = con.execute("SELECT COUNT(*) FROM events WHERE server_ts_ms >= ?", (since_ms,)).fetchone()[0]
        con.close()
    if events_24h < 200:
        print(f"nightly_pipeline: SKIP_MIN_ACTIVITY (events_24h={events_24h} < 200)")
        return 0
    print(f"nightly_pipeline: READY (events_24h={events_24h})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
