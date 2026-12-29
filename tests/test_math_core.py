import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_core.math_core import (
    BimodalLogNormalEM,
    DualMemoryState,
    boltzmann_thermostat,
    compute_c_rage,
    compute_v_raw,
    compute_v_s2,
    detect_doomscroll_circuit_breaker,
    hill_satiation,
    is_substantive_reply,
    lyapunov_echo_step,
    update_cluster_load,
)
from frostbite_core.text_sanitize import charikar_simhash64


def test_dwell_em_and_outlier_censor():
    rng = np.random.default_rng(42)
    skips = rng.lognormal(mean=6.2, sigma=0.45, size=650)
    reads = rng.lognormal(mean=9.8, sigma=0.50, size=350)
    clean = np.concatenate([skips, reads])
    em_clean = BimodalLogNormalEM.fit_dwell(clean)
    assert 1500.0 < em_clean.t_cut < 6000.0
    assert em_clean.posterior_s2(300.0) < 0.05
    assert em_clean.posterior_s2(25000.0) > 0.90

    # Inject 100 pocket/backgrounded outliers (650s - 3600s)
    outliers = rng.uniform(650_000.0, 3_600_000.0, size=100)
    em_dirty = BimodalLogNormalEM.fit_dwell(np.concatenate([clean, outliers]))
    rel_diff = abs(em_dirty.t_cut - em_clean.t_cut) / em_clean.t_cut
    assert rel_diff <= 0.03, f"Outlier shifted cutoff by {rel_diff:.4f}"

    # Video 5th EM modality
    vid_em = BimodalLogNormalEM.fit_video_completion(
        watch_ms=[800, 1200, 1500, 2000, 15000, 22000, 28000, 30000, 25000, 18000, 900, 1100],
        duration_ms=[30000] * 12,
    )
    assert 0.05 < vid_em.t_cut < 0.80


def test_rage_bait_vs_healthy_debate_and_substantive_reply():
    # Rage bait: 500 replies, 12 likes, 1 save, 18 hides, bridge_score=0.12
    c_rage = compute_c_rage(500, 12, 1, 0, 18, 0)
    assert c_rage > 0.80
    v_raw = compute_v_raw(0.9, saved=False, substantive_reply=False)
    v_s2 = compute_v_s2(v_raw, c_rage, bridge_score=0.12)
    assert v_s2 < v_raw * 0.55

    # Healthy debate: 80 replies, 60 likes, 28 saves, 1 hide, bridge_score=0.88
    c_healthy = compute_c_rage(80, 60, 28, 5, 1, 0)
    v_h = compute_v_s2(1.0, c_healthy, bridge_score=0.88)
    assert v_h >= 0.88

    # Substantive reply behavioral filter
    key = b"\x01" * 16
    post_sh = charikar_simhash64("Original engineering analysis on ARMv8 NEON cache lines", key)
    good_rep = "this aligns well with our cortex a53 benchmark where unrolling loops removed load use stalls"
    good_sh = charikar_simhash64(good_rep, key)
    assert is_substantive_reply(good_rep, post_sh, good_sh, [], sybil_trust=0.7, compose_gap_ms=9000)
    assert not is_substantive_reply("ok lol", post_sh, 0, [], sybil_trust=0.9, compose_gap_ms=9000)
    assert not is_substantive_reply(good_rep, post_sh, good_sh, [], sybil_trust=0.1, compose_gap_ms=9000)


def test_dual_memory_pivot_sim_and_guest_bleed():
    e_a = np.zeros(64, dtype=np.float32); e_a[0] = 1.0
    e_b = np.zeros(64, dtype=np.float32); e_b[1] = 1.0
    st = DualMemoryState(u_slow=e_a.copy(), u_fast=e_a.copy(), e_pivot=0.0, last_ts_ms=1_000_000)

    # (a) 1.2s accidental tap on orthogonal topic B
    u_eff, g = st.step(e_b, w_s2=0.15, ts_ms=1_005_000)
    assert g < 0.05
    assert float(np.dot(u_eff, e_b)) < 0.25  # negligible pivot

    # Pure single accidental tap from clean state:
    st_tap = DualMemoryState(u_slow=e_a.copy(), u_fast=e_a.copy(), e_pivot=0.0, last_ts_ms=1_000_000)
    u_tap, g_tap = st_tap.step(e_b, w_s2=0.01, ts_ms=1_001_200)
    assert g_tap < 0.05 and float(np.dot(u_tap, e_b)) < 0.02

    # (b) 3 consecutive System-2 actions on orthogonal topic B
    st_piv = DualMemoryState(u_slow=e_a.copy(), u_fast=e_a.copy(), e_pivot=0.0, last_ts_ms=1_000_000)
    for k in range(3):
        u_eff, g = st_piv.step(e_b, w_s2=0.95, ts_ms=1_000_000 + (k + 1) * 30_000)
    assert float(np.dot(u_eff, e_b)) > 0.85
    assert float(np.dot(st_piv.u_slow, e_a)) > 0.995

    # (c) 12h idle restores u_eff -> u_slow
    u_idle, _ = st_piv.current_u_eff(1_000_000 + 90_000 + 12 * 3600 * 1000)
    assert float(np.dot(u_idle, e_a)) > 0.99

    # Shared-device 20-min guest session + 4h gap preserves > 98% u_slow fidelity
    st_guest = DualMemoryState(u_slow=e_a.copy(), u_fast=e_a.copy(), last_ts_ms=0)
    for m in range(10):
        st_guest.step(e_b, w_s2=0.8, ts_ms=(m + 1) * 120_000)
    assert float(np.dot(st_guest.u_slow, e_a)) > 0.98


def test_hill_satiation_doomscroll_and_lyapunov_contract():
    load = 0.0
    for _ in range(5):
        load = update_cluster_load(load, dt_sec=10.0)
    assert hill_satiation(load) < 0.65

    # Doomscroll circuit breaker
    events = [{"r_s2": 0.12, "saved": False, "shared": False, "substantive_reply": False} for _ in range(16)]
    assert detect_doomscroll_circuit_breaker(events) is True

    # Boltzmann thermostat rises when entropy drops below H_target=1.85
    assert boltzmann_thermostat(0.4) > boltzmann_thermostat(2.2)

    # Lyapunov contraction from both extremes e=0.95 and e=0.05
    e_hi, e_lo = 0.95, 0.05
    for _ in range(80):
        e_hi = lyapunov_echo_step(e_hi)
        e_lo = lyapunov_echo_step(e_lo)
    assert abs(e_hi - e_lo) < 1e-4
