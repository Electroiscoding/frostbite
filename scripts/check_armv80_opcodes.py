#!/usr/bin/env python3
"""ARMv8.0-A / armv8l objdump disassembly audit rejecting sdot/udot/fmlal."""
import re
import subprocess
import sys

FORBIDDEN_RE = re.compile(r"\b(sdot|udot|fmlal|fmlal2|fmlsl|fmlsl2|smmla|ummla)\b", re.IGNORECASE)


def audit_binary(path: str) -> int:
    objdump_bin = "objdump"
    try:
        proc = subprocess.run([objdump_bin, "-d", path], capture_output=True, text=True, check=True)
    except Exception as exc:
        print(f"objdump failed on {path}: {exc}", file=sys.stderr)
        return 2
    bad_lines = []
    for line in proc.stdout.splitlines():
        if FORBIDDEN_RE.search(line):
            bad_lines.append(line.strip())
    if bad_lines:
        print(f"FAIL: Forbidden ARMv8.2+ opcodes found in {path}:", file=sys.stderr)
        for ln in bad_lines[:20]:
            print(f"  {ln}", file=sys.stderr)
        return 1
    print(f"PASS: Zero forbidden ARMv8.2+ opcodes (sdot/udot/fmlal) in {path} ({len(proc.stdout.splitlines())} disassembly lines)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: check_armv80_opcodes.py <binary>", file=sys.stderr)
        sys.exit(2)
    sys.exit(audit_binary(sys.argv[1]))
