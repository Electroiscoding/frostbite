#!/usr/bin/env python3
"""ARMv8.0-A / armv8l objdump disassembly audit rejecting ARMv8.2+ opcodes and checking NEON."""
import re
import subprocess
import sys

FORBIDDEN_RE = re.compile(
    r"\b(sdot|udot|usdot|fmlal|fmlal2|fmlsl|fmlsl2)\b|\b(smmla|ummla|usmmla)\s+v\d",
    re.IGNORECASE,
)
NEON_RE = re.compile(r"\b(vmull|vmlal|vpadal|vaddq|vld1q)\b", re.IGNORECASE)


def audit_binary(path: str, require_neon: bool = False) -> int:
    objdump_bin = "objdump"
    try:
        proc = subprocess.run([objdump_bin, "-d", path], capture_output=True, text=True, check=True)
    except Exception as exc:
        print(f"objdump failed on {path}: {exc}", file=sys.stderr)
        return 2
    lines = proc.stdout.splitlines()
    bad_lines = [ln.strip() for ln in lines if FORBIDDEN_RE.search(ln)]
    neon_hits = sum(1 for ln in lines if NEON_RE.search(ln))
    if bad_lines:
        print(f"FAIL: Forbidden ARMv8.2+ opcodes found in {path}:", file=sys.stderr)
        for ln in bad_lines[:20]:
            print(f"  {ln}", file=sys.stderr)
        return 1
    if require_neon and neon_hits == 0:
        print(f"FAIL: Zero ARMv8.0 NEON instructions (vmull/vmlal/vpadal) found in {path}", file=sys.stderr)
        return 1
    print(f"PASS: 0 forbidden ARMv8.2+ opcodes, {neon_hits} NEON instr hits in {path} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: check_armv80_opcodes.py <binary> [--require-neon]", file=sys.stderr)
        sys.exit(2)
    req = "--require-neon" in sys.argv[2:]
    sys.exit(audit_binary(sys.argv[1], require_neon=req))
