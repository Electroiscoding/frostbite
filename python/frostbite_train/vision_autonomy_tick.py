"""CLI Frost-Vision autonomy tick reading real SQLite vision_distill_pool counts."""
from __future__ import annotations
import argparse, os, sqlite3, sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--max-ram-mb", type=int, default=512)
    ap.add_argument("--max-soc-c", type=int, default=52)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    pool_rows = 0
    if os.path.exists(args.db):
        con = sqlite3.connect(args.db, timeout=5.0)
        try:
            pool_rows = con.execute("SELECT COUNT(*) FROM vision_distill_pool").fetchone()[0]
        except sqlite3.OperationalError:
            pool_rows = 0
        con.close()
    state = "GROQ_ACTIVE_COLLECTING" if pool_rows < 3000 else "FROST_VISION_READY_TO_DISTILL"
    print(f"vision_autonomy_tick: {state} (pool_rows={pool_rows})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
