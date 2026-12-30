"""CLI Frost-Vision autonomy tick executing the 6-stage SQLite state machine."""
from __future__ import annotations
import argparse, os, sqlite3, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from python.frostbite_train.media_worker import advance_vision_state, ensure_tables


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--max-ram-mb", type=int, default=512)
    ap.add_argument("--max-soc-c", type=int, default=52)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if not os.path.exists(args.db):
        print("vision_autonomy_tick: NO_DB (GROQ_ACTIVE)")
        return 0
    con = sqlite3.connect(args.db, timeout=5.0)
    ensure_tables(con)
    st = advance_vision_state(con)
    con.close()
    print(f"vision_autonomy_tick: stage={st['stage']} api_retired={st['api_retired']} pool_rows={st['pool_rows']} psi={st['psi']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
