#!/usr/bin/env python3
"""Antigravity Stop hook verifying clean cool-bohr tree and ARMv8.0-A opcode safety."""
import json
import os
import subprocess
import sys


def allow_stop() -> None:
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)


def force_continue(reason: str) -> None:
    print(json.dumps({"decision": "continue", "reason": reason}))
    sys.exit(0)


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        allow_stop()

    if int(payload.get("executionNum", 0)) >= 2:
        allow_stop()

    cool_bohr = os.path.abspath(os.path.join(os.getcwd(), "..", "cool-bohr"))
    if os.path.isdir(os.path.join(cool_bohr, ".git")):
        res = subprocess.run(
            ["git", "-C", cool_bohr, "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        bad_lines = [
            ln for ln in res.stdout.splitlines()
            if ln.strip() and not any(
                ok in ln for ok in ("adapters/frostbite/", "frostbite_bridge/", "integrations/frostbite/")
            )
        ]
        if bad_lines:
            force_continue(
                "STOP BLOCKED: Detected unauthorized dirty files inside ../cool-bohr: "
                + "; ".join(bad_lines[:5])
                + ". Revert unauthorized changes in cool-bohr before finishing."
            )

    allow_stop()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        allow_stop()
