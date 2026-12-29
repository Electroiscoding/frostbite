import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_core.rerank_ope import msprt_always_valid_pvalue


def test_msprt_aa_calibration():
    # 1,000 simulated A/A streams peeking every 50 events up to n=1000: empirical Type I FPR <= 0.01
    rng = np.random.default_rng(123)
    false_positives = 0
    tau_sq = (0.02) ** 2
    alpha = 0.01

    for _ in range(1000):
        a = rng.normal(0.5, 0.25, size=1000)
        b = rng.normal(0.5, 0.25, size=1000)
        p_av = 1.0
        for n in range(250, 1001, 50):
            delta = float(np.mean(b[:n]) - np.mean(a[:n]))
            v_n = float(np.var(a[:n], ddof=1) + np.var(b[:n], ddof=1))
            _, p_av = msprt_always_valid_pvalue(n, delta, v_n, tau_sq, p_av)
        if p_av <= alpha:
            false_positives += 1

    fpr = false_positives / 1000.0
    assert fpr <= 0.01, f"mSPRT A/A Type I FPR {fpr:.4f} exceeded 0.01"


def test_msprt_detects_real_shift():
    rng = np.random.default_rng(9)
    a = rng.normal(0.40, 0.20, size=1200)
    b = rng.normal(0.48, 0.20, size=1200)
    p_av = 1.0
    for n in range(250, 1201, 50):
        delta = float(np.mean(b[:n]) - np.mean(a[:n]))
        v_n = float(np.var(a[:n], ddof=1) + np.var(b[:n], ddof=1))
        _, p_av = msprt_always_valid_pvalue(n, delta, v_n, 4e-4, p_av)
    assert p_av <= 0.01
