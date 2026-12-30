"""Adaptive Quiet-Hour Scheduler: replaces hardcoded 3:00 AM cron with 14-day traffic-minimization."""
from __future__ import annotations
import argparse, json, os, sqlite3, subprocess, sys, time


def choose_quiet_hour(db_path: str, now_s: int | None = None) -> tuple[int, int, list[int]]:
    now = int(now_s if now_s is not None else time.time())
    counts = [0] * 24
    distinct_days = set()
    if os.path.exists(db_path):
        con = sqlite3.connect(db_path, timeout=5.0)
        since_ms = (now - 14 * 86400) * 1000
        try:
            for (ts_ms,) in con.execute("SELECT server_ts_ms FROM events WHERE server_ts_ms >= ?", (since_ms,)).fetchall():
                lt = time.localtime(ts_ms / 1000.0)
                counts[lt.tm_hour] += 1
                distinct_days.add((lt.tm_year, lt.tm_yday))
        except sqlite3.OperationalError:
            pass
        con.close()
    if len(distinct_days) < 7:
        return 3, len(distinct_days), counts
    quiet_h = min(range(24), key=lambda h: (counts[h], (h - 3) % 24))
    return quiet_h, len(distinct_days), counts


def already_ran_today(db_path: str, today_str: str) -> tuple[bool, int]:
    if not os.path.exists(db_path):
        return False, 0
    con = sqlite3.connect(db_path, timeout=5.0)
    ran, last_fin = False, 0
    try:
        r = con.execute("SELECT run_date, finished_ts FROM nightly_runs ORDER BY run_id DESC LIMIT 1").fetchone()
        if r:
            ran = (str(r[0]) == today_str)
            last_fin = int(r[1] or 0)
    except sqlite3.OperationalError:
        pass
    con.close()
    return ran, last_fin


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.expanduser("~/frostbite/data/frostbite.db"))
    ap.add_argument("--run-nightly", default=os.path.expanduser("~/frostbite/ops/redmi9i/run_nightly.sh"))
    ap.add_argument("--state-out", default=os.path.expanduser("~/frostbite/run/next_quiet_hour.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    now_s = int(time.time())
    lt = time.localtime(now_s)
    today_str = time.strftime("%Y-%m-%d", lt)
    quiet_h, days_cnt, counts = choose_quiet_hour(args.db, now_s)

    os.makedirs(os.path.dirname(os.path.abspath(args.state_out)), exist_ok=True)
    with open(args.state_out, "w", encoding="utf-8") as f:
        json.dump({"next_quiet_hour": quiet_h, "history_days": days_cnt, "updated_ts": now_s}, f)

    ran_today, last_fin = already_ran_today(args.db, today_str)
    overdue = (now_s - last_fin) >= 86400
    should_run = (not ran_today) and (lt.tm_hour == quiet_h or overdue)
    print(f"adaptive_cron: quiet_hour={quiet_h:02d}:00 cur_hour={lt.tm_hour:02d}:00 history_days={days_cnt} ran_today={ran_today} should_run={should_run}")

    if should_run and not args.dry_run and os.path.exists(args.run_nightly):
        env = {**os.environ, "CHOSEN_QUIET_HOUR": str(quiet_h)}
        subprocess.run(["bash", args.run_nightly], env=env, check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
