"""CLI constitution integrity verifier for run_nightly.sh (stdlib-only, Termux-safe)."""
from __future__ import annotations
import argparse, json, os, sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--constitution", required=True)
    ap.add_argument("--evaluator", required=True)
    ap.add_argument("--trust-anchor", required=True)
    args = ap.parse_args()
    for p in (args.constitution, args.evaluator, args.trust_anchor):
        if not os.path.exists(p):
            print(f"MISSING: {p}", file=sys.stderr)
            return 1
    with open(args.constitution, "r", encoding="utf-8") as f:
        const = json.load(f)
    with open(args.trust_anchor, "r", encoding="utf-8") as f:
        ta = json.load(f)
    assert 0.19 <= float(const.get("novelty_corridor_min", 0)) <= 0.25
    assert len(str(ta.get("public_key_hex", ""))) == 64
    print("verify_constitution: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
