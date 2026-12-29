import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_core.rerank_ope import (
    LowOverlapError,
    WarmStartLinUCB,
    evaluate_ope,
    fax_pdpp_rerank,
)


def test_fax_pdpp_diversity_and_bandit():
    rng = np.random.default_rng(7)
    # First 10 items are near-identical clones on axis 0; next 20 span diverse orthogonal clusters
    emb = rng.normal(0.0, 0.05, size=(30, 64))
    emb[:10, 0] = 5.0
    for j in range(10, 30):
        emb[j, (j - 10) % 16 + 1] = 5.0
    rel = np.concatenate([np.full(10, 0.95), np.linspace(0.90, 0.70, 20)])

    sel = fax_pdpp_rerank(rel, emb, n_select=20, alpha_u=0.5)
    assert len(sel) == 20 and len(set(sel)) == 20
    # Near-identical clones must be heavily repelled rather than taking all top slots
    clone_cnt = sum(1 for idx in sel[:10] if idx < 10)
    assert clone_cnt <= 3

    bandit = WarmStartLinUCB(d_b=16)
    arms = rng.normal(0.0, 0.5, size=(6, 16))
    chosen, prop = bandit.score_and_propensities(arms, rng=rng)
    assert 0 <= chosen < 6 and prop >= 1e-4
    bandit.update(arms[chosen], reward=0.8)


def test_ope_ess_hard_gate():
    # Good overlap -> passes
    res = evaluate_ope(
        rewards=[1.0, 0.0, 1.0, 0.5] * 25,
        logging_propensities=[0.25] * 100,
        target_probs=[0.25] * 100,
        reward_hats=[0.6] * 100,
    )
    assert res["ess_ratio"] > 0.95

    # Low overlap (ESS = 0.08 < 0.35) -> must raise LowOverlapError
    pi_e = [1.0] * 8 + [0.001] * 92
    pi_b = [0.01] * 8 + [0.99] * 92
    with pytest.raises(LowOverlapError):
        evaluate_ope(rewards=[1.0] * 100, logging_propensities=pi_b, target_probs=pi_e)
