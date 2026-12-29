"""FaX Cholesky pDPP, Warm-Start LinUCB Novelty Bandit, SNIPS/DR/ESS OPE, and Anytime-Valid mSPRT."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


class LowOverlapError(RuntimeError):
    """Raised when counterfactual ESS < 0.35 * N."""


def fax_pdpp_rerank(
    relevance: Sequence[float],
    embeddings: np.ndarray,
    n_select: int = 20,
    alpha_u: float = 0.5,
    eps_jitter: float = 1e-6,
) -> List[int]:
    """Chen et al. (2018) Fast Greedy MAP DPP via incremental rank-1 Cholesky updates."""
    m = len(relevance)
    if m == 0 or n_select <= 0:
        return []
    k = min(n_select, m)

    rel = np.asarray(relevance, dtype=np.float64)
    rel = np.where(np.isfinite(rel), rel, 0.0)
    emb = np.asarray(embeddings, dtype=np.float64)
    emb = np.where(np.isfinite(emb), emb, 0.0)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_u = emb / np.maximum(norms, 1e-12)

    q_scores = np.exp(np.clip(alpha_u * rel, -20.0, 20.0))
    # L_ii = q_i^2 * (1.0 + eps_jitter)
    di2s = (q_scores ** 2) * (1.0 + eps_jitter)
    cis = np.zeros((k, m), dtype=np.float64)

    selected: List[int] = []
    chosen_mask = np.zeros(m, dtype=bool)

    best_idx = int(np.argmax(di2s))
    selected.append(best_idx)
    chosen_mask[best_idx] = True

    for step in range(1, k):
        last = selected[-1]
        d_last = math.sqrt(max(di2s[last], 1e-12))
        # Kernel row L_{last, :}
        sim_row = emb_u[last] @ emb_u.T
        l_row = q_scores[last] * q_scores * sim_row
        l_row[last] *= 1.0 + eps_jitter

        if step > 1:
            proj = cis[: step - 1, last] @ cis[: step - 1, :]
            eis = (l_row - proj) / d_last
        else:
            eis = l_row / d_last

        cis[step - 1, :] = eis
        di2s = np.maximum(0.0, di2s - eis * eis)
        di2s[chosen_mask] = -1.0
        best_idx = int(np.argmax(di2s))
        if di2s[best_idx] <= 1e-12:
            # Fill remaining deterministically by relevance if kernel degenerates
            rem = [i for i in np.argsort(-rel) if not chosen_mask[int(i)]]
            if not rem:
                break
            best_idx = int(rem[0])
        selected.append(best_idx)
        chosen_mask[best_idx] = True

    return selected


class WarmStartLinUCB:
    """d_b=16 Sherman-Morrison contextual bandit for slots {4,8,12,16,20} (20%-30% novelty)."""

    NOVELTY_SLOTS_0IDX = (3, 7, 11, 15, 19)

    def __init__(self, d_b: int = 16, alpha: float = 1.2, reg: float = 1.0) -> None:
        self.d_b = d_b
        self.alpha = alpha
        self.a_inv = np.eye(d_b, dtype=np.float64) / reg
        self.b = np.zeros(d_b, dtype=np.float64)

    def score_and_propensities(
        self,
        contexts: np.ndarray,
        rng: np.random.Generator | None = None,
        random_slice_prob: float = 0.02,
    ) -> Tuple[int, float]:
        x = np.asarray(contexts, dtype=np.float64)
        n_arms = x.shape[0]
        if n_arms == 0:
            raise ValueError("Empty candidate arms")
        theta = self.a_inv @ self.b
        ucb = np.zeros(n_arms, dtype=np.float64)
        for i in range(n_arms):
            xi = x[i]
            mean = float(np.dot(theta, xi))
            unc = math.sqrt(max(0.0, float(xi @ self.a_inv @ xi)))
            ucb[i] = mean + self.alpha * unc

        best = int(np.argmax(ucb))
        # Softmax propensity over UCB + 2% uniform overlap floor
        shifted = np.clip(ucb - np.max(ucb), -30.0, 0.0)
        probs = np.exp(shifted)
        probs = probs / np.sum(probs)
        probs = (1.0 - random_slice_prob) * probs + (random_slice_prob / n_arms)

        if rng is not None and rng.random() < random_slice_prob:
            chosen = int(rng.integers(0, n_arms))
        else:
            chosen = best
        return chosen, float(max(probs[chosen], 1e-4))

    def update(self, context: np.ndarray, reward: float) -> None:
        x = np.asarray(context, dtype=np.float64)
        ax = self.a_inv @ x
        denom = 1.0 + float(np.dot(x, ax))
        self.a_inv = self.a_inv - np.outer(ax, ax) / max(denom, 1e-12)
        self.b += float(reward) * x


def evaluate_ope(
    rewards: Sequence[float],
    logging_propensities: Sequence[float],
    target_probs: Sequence[float],
    reward_hats: Sequence[float] | None = None,
    clip_w: float = 10.0,
    min_ess_ratio: float = 0.35,
) -> Dict[str, float]:
    r = np.asarray(rewards, dtype=np.float64)
    pi_b = np.maximum(np.asarray(logging_propensities, dtype=np.float64), 1e-6)
    pi_e = np.asarray(target_probs, dtype=np.float64)
    n = len(r)
    if n == 0:
        raise LowOverlapError("Empty evaluation log")

    w_raw = pi_e / pi_b
    w = np.minimum(w_raw, clip_w)
    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w * w))
    ess = (sum_w * sum_w) / max(sum_w2, 1e-12)
    ess_ratio = ess / n
    if ess_ratio < min_ess_ratio:
        raise LowOverlapError(f"ESS ratio {ess_ratio:.4f} < {min_ess_ratio:.2f} hard floor")

    snips = float(np.sum(w * r) / max(sum_w, 1e-12))
    if reward_hats is not None:
        r_hat = np.asarray(reward_hats, dtype=np.float64)
        dr = float(np.mean(r_hat + w * (r - r_hat)))
    else:
        dr = snips
    return {"snips": snips, "dr": dr, "ess": ess, "ess_ratio": ess_ratio}


def msprt_always_valid_pvalue(
    n: int,
    delta_n: float,
    v_n: float,
    tau_sq: float,
    prev_min_p: float = 1.0,
) -> Tuple[float, float]:
    if n <= 0 or v_n <= 1e-12 or tau_sq <= 0.0:
        return 1.0, min(1.0, prev_min_p)
    ratio = v_n / (v_n + n * tau_sq)
    exponent = ((n * n) * tau_sq * (delta_n * delta_n)) / (2.0 * v_n * (v_n + n * tau_sq))
    exponent = min(exponent, 50.0)
    lam = math.sqrt(ratio) * math.exp(exponent)
    p_cur = max(0.0, min(1.0, 1.0 / max(lam, 1e-12)))
    p_av = min(prev_min_p, p_cur)
    return lam, p_av
