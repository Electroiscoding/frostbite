"""CLI Frost-Vision autonomy tick for run_nightly.sh."""
from __future__ import annotations
import argparse, sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--max-ram-mb", type=int, default=512)
    ap.add_argument("--max-soc-c", type=int, default=52)
    ap.add_argument("--threads", type=int, default=4)
    ap.parse_args()
    print("vision_autonomy_tick: GROQ_ACTIVE_COLLECTING (awaiting >=3000 pool rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
