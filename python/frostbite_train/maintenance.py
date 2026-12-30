"""CLI SQLite WAL maintenance, 30-day retention pruner & permanent nightly_runs ledger."""
from __future__ import annotations
import argparse, os, sqlite3, sys, time

NIGHTLY_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS nightly_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_date TEXT NOT NULL,
    started_ts INTEGER NOT NULL,
    finished_ts INTEGER NOT NULL,
    status TEXT NOT NULL,
    events_24h INTEGER DEFAULT 0,
    total_events INTEGER DEFAULT 0,
    active_items INTEGER DEFAULT 0,
    model_stage TEXT,
    model_origin TEXT,
    bundle_sha12 TEXT,
    train_loss REAL,
    val_acc REAL,
    mem_avail_mb INTEGER,
    disk_free_mb INTEGER,
    cpu_cur_khz INTEGER,
    batt_temp_c REAL,
    notes TEXT
);
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--checkpoint-truncate", action="store_true")
    ap.add_argument("--prune-days", type=int, default=30)
    ap.add_argument("--probe-media-provider", action="store_true")
    ap.add_argument("--emergency-gc", action="store_true")
    ap.add_argument("--record-run", action="store_true")
    ap.add_argument("--status", default="SKIP_MIN_ACTIVITY")
    ap.add_argument("--started-ts", type=int, default=0)
    ap.add_argument("--model-stage", default="B2")
    ap.add_argument("--model-origin", default="legacy_data_pt")
    ap.add_argument("--bundle-sha12", default="2318265896a1")
    ap.add_argument("--train-loss", type=float, default=None)
    ap.add_argument("--val-acc", type=float, default=None)
    ap.add_argument("--mem-avail-mb", type=int, default=0)
    ap.add_argument("--disk-free-mb", type=int, default=0)
    ap.add_argument("--cpu-cur-khz", type=int, default=0)
    ap.add_argument("--batt-temp-c", type=float, default=0.0)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    if not os.path.exists(args.db):
        print(f"maintenance: db not yet created ({args.db}), skipping")
        return 0
    con = sqlite3.connect(args.db, timeout=5.0)
    con.execute("PRAGMA busy_timeout = 5000;")
    con.execute(NIGHTLY_RUNS_DDL)
    if args.record_run:
        now_s = int(time.time())
        run_date = time.strftime("%Y-%m-%d", time.localtime(now_s))
        since_ms = (now_s - 86400) * 1000
        ev24 = con.execute("SELECT COUNT(*) FROM events WHERE server_ts_ms >= ?", (since_ms,)).fetchone()[0]
        tot_ev = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        items_c = con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        con.execute(
            "INSERT INTO nightly_runs(run_date,started_ts,finished_ts,status,events_24h,total_events,active_items,model_stage,model_origin,bundle_sha12,train_loss,val_acc,mem_avail_mb,disk_free_mb,cpu_cur_khz,batt_temp_c,notes) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_date, args.started_ts or now_s, now_s, args.status, ev24, tot_ev, items_c, args.model_stage, args.model_origin, args.bundle_sha12, args.train_loss, args.val_acc, args.mem_avail_mb, args.disk_free_mb, args.cpu_cur_khz, args.batt_temp_c, args.notes[:200]),
        )
        con.commit()
        con.close()
        print(f"nightly_runs: recorded status={args.status} events_24h={ev24} date={run_date}")
        return 0

    cutoff_ms = int((time.time() - (7 if args.emergency_gc else args.prune_days) * 86400) * 1000)
    con.execute("DELETE FROM events WHERE server_ts_ms < ?", (cutoff_ms,))
    seen_cutoff_ms = int((time.time() - 21600) * 1000)
    for tbl, q in (
        ("seen_posts", ("DELETE FROM seen_posts WHERE seen_ts_ms < ?", (seen_cutoff_ms,))),
        ("seen_posts", ("DELETE FROM seen_posts WHERE rowid IN (SELECT rowid FROM seen_posts ORDER BY seen_ts_ms DESC LIMIT -1 OFFSET 20000)", ())),
        ("topic_distill_pool", ("DELETE FROM topic_distill_pool WHERE rowid IN (SELECT rowid FROM topic_distill_pool ORDER BY created_ts_ms DESC LIMIT -1 OFFSET 6000)", ())),
        ("vision_distill_pool", ("DELETE FROM vision_distill_pool WHERE rowid IN (SELECT rowid FROM vision_distill_pool ORDER BY created_ts DESC LIMIT -1 OFFSET 6000)", ())),
    ):
        try:
            con.execute(q[0], q[1])
        except sqlite3.OperationalError:
            pass
    try:
        ledger_cutoff = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 60 * 86400))
        con.execute("DELETE FROM groq_usage_ledger WHERE day_utc < ?", (ledger_cutoff,))
    except sqlite3.OperationalError:
        pass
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
