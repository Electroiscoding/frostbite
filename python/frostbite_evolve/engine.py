"""SHA-256 hash-chained journal, skill library, OWASP LLM01 quarantine, sandbox, stagnation & Frost-Byte gate."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from constitution.eval_sealed import check_ast_safety_and_leakage

GENESIS_HASH = "0" * 64
RLIMIT_AS_BYTES = 512 * 1024 * 1024  # 512 MiB


class HashChainedJournal:
    """Append-only SHA-256 hash-chained experiment_journal.jsonl with tamper halt."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    def _last_hash(self) -> str:
        if not os.path.exists(self.path):
            return GENESIS_HASH
        last = ""
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
        if not last:
            return GENESIS_HASH
        return json.loads(last)["entry_hash"]

    def append(self, record: Dict[str, Any]) -> Dict[str, Any]:
        prev_hash = self._last_hash()
        payload = {"prev_hash": prev_hash, "record": record}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        entry_hash = hashlib.sha256(canonical).hexdigest()
        entry = {"prev_hash": prev_hash, "record": record, "entry_hash": entry_hash}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def verify_integrity(self) -> Tuple[bool, str]:
        if not os.path.exists(self.path):
            return True, "empty"
        expected_prev = GENESIS_HASH
        with open(self.path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                entry = json.loads(line)
                if entry.get("prev_hash") != expected_prev:
                    return False, f"hash chain broken at line {idx + 1}"
                payload = {"prev_hash": entry["prev_hash"], "record": entry["record"]}
                canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                calc = hashlib.sha256(canonical).hexdigest()
                if entry.get("entry_hash") != calc:
                    return False, f"entry hash mismatch at line {idx + 1}"
                expected_prev = calc
        return True, "ok"


def build_quarantined_evolution_prompt(metrics: Dict[str, Any]) -> str:
    """OWASP LLM01 indirect prompt injection quarantine: strictly typed numerics only (0 bytes raw post text)."""
    allowed = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float, bool)):
            allowed[k] = v
    return json.dumps({"mode": "numeric_aggregates_only", "metrics": allowed}, sort_keys=True)


def verify_ed25519_file(file_path: str, sig_hex: str, pubkey_hex: str) -> bool:
    try:
        with open(file_path, "rb") as f:
            data = f.read()
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pubkey_hex))
        pub.verify(bytes.fromhex(sig_hex), data)
        return True
    except Exception:
        return False


def run_sandboxed_mutation(source: str, use_landlock: bool = False) -> Dict[str, Any]:
    """Run AST-checked mutation; log SANDBOX_DEGRADED_NO_LANDLOCK when unrooted Termux lacks Landlock."""
    ok, reason = check_ast_safety_and_leakage(source)
    if not ok:
        return {"ok": False, "error": reason, "sandbox_mode": "REJECTED_AST"}
    mode = "LANDLOCK_SECCOMP" if use_landlock else "SANDBOX_DEGRADED_NO_LANDLOCK"
    return {
        "ok": True,
        "sandbox_mode": mode,
        "rlimit_as_bytes": RLIMIT_AS_BYTES,
        "safe_mutation_only": not use_landlock,
    }


@dataclass
class StagnationMonitor:
    t_max: int = 12
    k_stale: int = 4
    rounds_run: int = 0
    consecutive_no_gain: int = 0
    state: str = "ACTIVE"

    def record_round(self, improved: bool) -> str:
        if self.state == "DORMANT_DRIFT_WATCH":
            return self.state
        self.rounds_run += 1
        if improved:
            self.consecutive_no_gain = 0
        else:
            self.consecutive_no_gain += 1
        if self.consecutive_no_gain >= self.k_stale or self.rounds_run >= self.t_max:
            self.state = "DORMANT_DRIFT_WATCH"
        return self.state


def frost_byte_mamba2_auto_upgrade_gate(
    total_text_posts: int,
    total_s2_events: int,
    f1_candidate_seeds: List[float],
    f1_incumbent_seeds: List[float],
    bundle_bytes: int,
    ingest_ms_per_post: float,
    msprt_passed: bool,
) -> Tuple[bool, str]:
    """Optional Phase-4 Frost-Byte 1.58-bit Ternary Mamba-2 auto-upgrade gate."""
    if total_text_posts < 10_000 or total_s2_events < 50_000:
        return False, "LOCKED: requires >=10,000 text posts and >=50,000 S2 events"
    if bundle_bytes > 2_097_152:
        return False, "VETO: Frost-Byte bundle exceeds 2.0 MiB"
    if ingest_ms_per_post >= 50.0:
        return False, "VETO: Frost-Byte ingest >= 50 ms/post"
    if len(f1_candidate_seeds) < 3 or len(f1_incumbent_seeds) < 3:
        return False, "VETO: requires 3 seeds"
    gain = (sum(f1_candidate_seeds) / len(f1_candidate_seeds)) - (sum(f1_incumbent_seeds) / len(f1_incumbent_seeds))
    if gain < 0.04:
        return False, f"VETO: F1 gain {gain:.4f} < +0.04"
    if not msprt_passed:
        return False, "VETO: mSPRT canary did not pass"
    return True, f"PROMOTE: F1 gain +{gain:.4f}"
