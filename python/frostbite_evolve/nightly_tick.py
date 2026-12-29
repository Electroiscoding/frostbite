"""CLI evolution nightly tick checking real SQLite counts and Frost-Byte gate."""
from __future__ import annotations
import argparse, os, sqlite3, sys, time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--max-trials", type=int, default=12)
    ap.add_argument("--max-soc-c", type=int, default=52)
    args = ap.parse_args()
    items_cnt, events_cnt, events_24h = 0, 0, 0
    if os.path.exists(args.db):
        con = sqlite3.connect(args.db, timeout=5.0)
        items_cnt = con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        events_cnt = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        since_ms = int((time.time() - 86400) * 1000)
        events_24h = con.execute("SELECT COUNT(*) FROM events WHERE server_ts_ms >= ?", (since_ms,)).fetchone()[0]
        con.close()
    fb_ok = (items_cnt >= 10000 and events_cnt >= 50000)
    state = "ACTIVE_EVOLVE" if events_24h >= 200 else "DORMANT_DRIFT_WATCH"
    print(f"evolve.nightly_tick: {state} items={items_cnt} events={events_cnt} events_24h={events_24h} frost_byte_unlocked={fb_ok}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
