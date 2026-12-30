"""Nightly tick for Frost-Topic distillation & retirement state machine."""
from __future__ import annotations
import argparse, json, os, sqlite3, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from python.frostbite_train.groq_client import get_budget_status
from python.frostbite_train.topic_classifier import advance_topic_state, ensure_topic_tables


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="")
    ap.add_argument("--model-dir", default="")
    args = ap.parse_args()
    if not args.db or not os.path.exists(args.db):
        print("topic_autonomy_tick: NO_DB (GROQ_ACTIVE)")
        return 0
    mdir = args.model_dir or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
    con = sqlite3.connect(args.db, timeout=5.0)
    ensure_topic_tables(con)
    st = advance_topic_state(con, args.db, mdir)
    bd = get_budget_status(con, "text", int(os.environ.get("GROQ_TEXT_DAILY_CAP", "200")))
    con.commit()
    con.close()
    print(f"topic_autonomy_tick: {json.dumps({'stage': st['stage'], 'api_retired': st['api_retired'], 'pool_rows': st['pool_rows'], 'local_macro_f1': st['local_macro_f1'], 'groq_calls_today': bd['calls_today']})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
