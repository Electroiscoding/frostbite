#!/usr/bin/env python3
"""Fail-closed Antigravity PreToolUse guard protecting cool-bohr and immutable files."""
import json
import os
import re
import sys

COOL_BOHR_ALLOWED_SUBPATHS = (
    "/adapters/frostbite/",
    "/frostbite_bridge/",
    "/integrations/frostbite/",
)

DANGEROUS_SHELL_PATTERNS = (
    r"\brm\s+-[rRfF]*\b",
    r"\bgit\s+push\s+--force\b",
    r"\bgit\s+reset\s+--hard\b",
    r"\bsudo\b",
    r"\bchmod\s+777\b",
    r"\bcurl\b.*\|\s*(sh|bash)",
    r"constitution\.json",
    r"eval_sealed\.py",
)


def emit(decision: str, reason: str = "") -> None:
    out = {"decision": decision}
    if reason:
        out["reason"] = reason
    print(json.dumps(out))
    sys.exit(0)


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        emit("deny", f"Fail-closed hook JSON parse error: {exc}")

    tool_name = str(payload.get("toolName") or payload.get("tool_name") or "")
    tool_args = (
        payload.get("toolInput")
        or payload.get("tool_input")
        or payload.get("arguments")
        or {}
    )
    args_str = json.dumps(tool_args)

    if tool_name in ("write_file", "edit_file"):
        raw_path = str(
            tool_args.get("path")
            or tool_args.get("file_path")
            or tool_args.get("target_file")
            or ""
        )
        norm_path = os.path.normpath(raw_path).replace("\\", "/")

        if norm_path.endswith(("constitution.json", "eval_sealed.py", "trust_anchor.json")):
            emit("deny", "BLOCKED: Immutable Constitutional/Evaluator files are protected.")

        if "/cool-bohr/" in f"/{norm_path}/" or norm_path.startswith("cool-bohr/"):
            if any(sub in norm_path for sub in COOL_BOHR_ALLOWED_SUBPATHS):
                emit(
                    "force_ask",
                    f"cool-bohr adapter edit requires explicit human approval: {norm_path}",
                )
            emit(
                "deny",
                f"BLOCKED: Unauthorized write inside cool-bohr: {norm_path}. "
                "cool-bohr is READ-ONLY outside the approved Hexagonal API adapter path.",
            )
        emit("allow")

    if tool_name == "run_command":
        cmd = str(tool_args.get("command") or tool_args.get("cmd") or args_str)
        for pat in DANGEROUS_SHELL_PATTERNS:
            if re.search(pat, cmd):
                emit("deny", f"BLOCKED dangerous shell pattern ({pat}) in: {cmd[:140]}")
        if "cool-bohr" in cmd and re.search(
            r"(>|>>|\bsed\s+-i|\bmv\b|\bcp\b|\brm\b|\btee\b|\bpatch\b)", cmd
        ):
            emit(
                "force_ask",
                f"Shell command appears to modify cool-bohr; human confirmation required: {cmd[:140]}",
            )
        emit("allow")

    emit("allow")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        emit("deny", f"Fail-closed unexpected guard exception: {exc}")
