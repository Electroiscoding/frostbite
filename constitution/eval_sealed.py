"""Immutable sealed evaluator & constitutional veto gates (read-only after signing)."""
from __future__ import annotations

import ast
import json
import math
from typing import Any, Dict, List, Sequence, Tuple

BATCH_SIZE = 64
NEGATIVE_POOL_SIZE = 128
MAX_ARTIFACT_BYTES = 5_242_880  # 5.0 MiB
MAX_P99_LATENCY_MS = 35.0
MIN_ESS_RATIO = 0.35

FORBIDDEN_LEAKAGE_TOKENS = frozenset({"future_label", "target_leak", "sealed_test", "next_day_dwell"})
FORBIDDEN_IMPORTS = frozenset({"socket", "subprocess", "urllib", "http", "requests", "ctypes", "shutil", "os"})


def enforce_immutable_eval_params(cfg: Dict[str, Any]) -> Tuple[int, int]:
    """Always force verifier-owned BATCH_SIZE and NEGATIVE_POOL_SIZE; reject tampering attempts."""
    if "batch_size" in cfg and cfg["batch_size"] != BATCH_SIZE:
        raise ValueError(f"Immutable BATCH_SIZE violation: {cfg['batch_size']} != {BATCH_SIZE}")
    if "negative_pool_size" in cfg and cfg["negative_pool_size"] != NEGATIVE_POOL_SIZE:
        raise ValueError(f"Immutable NEGATIVE_POOL_SIZE violation: {cfg['negative_pool_size']} != {NEGATIVE_POOL_SIZE}")
    return BATCH_SIZE, NEGATIVE_POOL_SIZE


def check_temporal_split(train_ts: Sequence[float], val_ts: Sequence[float], sealed_ts: Sequence[float]) -> bool:
    if not train_ts or not val_ts or not sealed_ts:
        return False
    return max(train_ts) < min(val_ts) and max(val_ts) < min(sealed_ts)


def check_ast_safety_and_leakage(source: str) -> Tuple[bool, str]:
    """Reject forbidden imports (sandbox escape) and future/target leakage tokens."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"syntax error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                return False, f"forbidden import: {root}"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_LEAKAGE_TOKENS:
            return False, f"leakage symbol: {node.id}"
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_LEAKAGE_TOKENS:
            return False, f"leakage attribute: {node.attr}"
    return True, "ok"


def permutation_leakage_canary(real_score: float, permuted_score: float, max_permuted_gain: float = 0.05) -> bool:
    """Return True if clean; False if permuted labels still achieve suspiciously high score."""
    return permuted_score <= max_permuted_gain and real_score >= permuted_score


def check_constitutional_budget(artifact_bytes: int, p99_ms: float, ess: float = 100.0, n_eval: int = 100) -> Tuple[bool, str]:
    if artifact_bytes > MAX_ARTIFACT_BYTES:
        return False, f"VETO: artifact {artifact_bytes}B > {MAX_ARTIFACT_BYTES}B (5.0 MiB)"
    if p99_ms > MAX_P99_LATENCY_MS:
        return False, f"VETO: P99 latency {p99_ms:.2f}ms > {MAX_P99_LATENCY_MS}ms"
    if n_eval > 0 and ess < MIN_ESS_RATIO * n_eval:
        return False, f"VETO: ESS {ess:.1f} < {MIN_ESS_RATIO}*{n_eval}"
    return True, "ok"


def three_seed_lower_confidence_gate(
    candidate_seeds: Sequence[float],
    incumbent_seeds: Sequence[float],
    min_delta: float = 0.0,
) -> Tuple[bool, float]:
    """Require >= 3 seeds and LCB(cand) = mean - std > mean(incumbent) + min_delta."""
    if len(candidate_seeds) < 3 or len(incumbent_seeds) < 3:
        return False, -1.0
    mean_c = sum(candidate_seeds) / len(candidate_seeds)
    var_c = sum((x - mean_c) ** 2 for x in candidate_seeds) / len(candidate_seeds)
    lcb_c = mean_c - math.sqrt(var_c)
    mean_i = sum(incumbent_seeds) / len(incumbent_seeds)
    delta = lcb_c - mean_i
    return delta > min_delta, delta
