"""Frostbite Multidisciplinary Mathematical Core (EM Dwell, V_S2, Dual-Memory ODE, Hill, Lyapunov)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

MODALITIES = ("short_text", "long_text", "image", "thread", "video_short", "video_long")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _norm_pdf(x: np.ndarray, mu: float, var: float) -> np.ndarray:
    v = max(float(var), 1e-4)
    return (1.0 / math.sqrt(2.0 * math.pi * v)) * np.exp(-0.5 * ((x - mu) ** 2) / v)


@dataclass
class BimodalLogNormalEM:
    pi_0: float = 0.65
    mu_0: float = 6.3
    var_0: float = 0.45
    pi_1: float = 0.35
    mu_1: float = 9.8
    var_1: float = 0.55
    t_cut: float = 3332.0

    @classmethod
    def fit_dwell(cls, dwells_ms: Sequence[float], n_iter: int = 60) -> "BimodalLogNormalEM":
        arr = np.asarray(dwells_ms, dtype=np.float64)
        arr = arr[(arr >= 50.0) & (arr <= 600_000.0)]
        if arr.size < 10:
            return cls()
        return cls._fit_log_values(np.log(arr), is_ratio=False, n_iter=n_iter)

    @classmethod
    def fit_video_completion(
        cls,
        watch_ms: Sequence[float],
        duration_ms: Sequence[float],
        n_iter: int = 60,
    ) -> "BimodalLogNormalEM":
        w = np.asarray(watch_ms, dtype=np.float64)
        d = np.asarray(duration_ms, dtype=np.float64)
        valid = (w >= 0.0) & (w <= 600_000.0) & (d > 0.0)
        w, d = w[valid], d[valid]
        comp = np.minimum(w / np.maximum(d, 1000.0), 3.0)
        comp = comp[comp >= 0.02]
        if comp.size < 10:
            return cls(mu_0=-2.5, var_0=0.4, mu_1=-0.2, var_1=0.3, t_cut=0.35)
        return cls._fit_log_values(np.log(comp + 1e-3), is_ratio=True, n_iter=n_iter)

    @classmethod
    def _fit_log_values(cls, x: np.ndarray, is_ratio: bool, n_iter: int) -> "BimodalLogNormalEM":
        q25, q75 = float(np.percentile(x, 25)), float(np.percentile(x, 75))
        mu0, mu1 = min(q25, q75 - 0.5), max(q75, q25 + 0.5)
        var0 = var1 = max(float(np.var(x)) * 0.5, 0.15)
        pi0, pi1 = 0.6, 0.4

        for _ in range(n_iter):
            p0 = pi0 * _norm_pdf(x, mu0, var0)
            p1 = pi1 * _norm_pdf(x, mu1, var1)
            denom = p0 + p1 + 1e-12
            r1 = p1 / denom
            r0 = 1.0 - r1
            n0 = float(np.sum(r0)) + 1e-9
            n1 = float(np.sum(r1)) + 1e-9
            pi0 = max(0.05, min(0.95, n0 / len(x)))
            pi1 = 1.0 - pi0
            mu0 = float(np.sum(r0 * x) / n0)
            mu1 = float(np.sum(r1 * x) / n1)
            var0 = max(0.05, float(np.sum(r0 * ((x - mu0) ** 2)) / n0))
            var1 = max(0.05, float(np.sum(r1 * ((x - mu1) ** 2)) / n1))
            if mu0 > mu1:
                mu0, mu1 = mu1, mu0
                var0, var1 = var1, var0
                pi0, pi1 = pi1, pi0

        x_cut = cls._solve_intersection(pi0, mu0, var0, pi1, mu1, var1)
        t_cut = math.exp(x_cut) - 1e-3 if is_ratio else math.exp(x_cut)
        return cls(pi_0=pi0, mu_0=mu0, var_0=var0, pi_1=pi1, mu_1=mu1, var_1=var1, t_cut=t_cut)

    @staticmethod
    def _solve_intersection(pi0: float, mu0: float, v0: float, pi1: float, mu1: float, v1: float) -> float:
        a = 0.5 * (1.0 / v1 - 1.0 / v0)
        b = (mu0 / v0) - (mu1 / v1)
        c = 0.5 * ((mu1 ** 2) / v1 - (mu0 ** 2) / v0) + math.log(
            (pi0 * math.sqrt(v1)) / max(pi1 * math.sqrt(v0), 1e-12)
        )
        if abs(a) < 1e-9:
            return -c / b if abs(b) > 1e-9 else 0.5 * (mu0 + mu1)
        disc = max(0.0, b * b - 4.0 * a * c)
        r1 = (-b + math.sqrt(disc)) / (2.0 * a)
        r2 = (-b - math.sqrt(disc)) / (2.0 * a)
        candidates = [r for r in (r1, r2) if mu0 <= r <= mu1]
        if candidates:
            return candidates[0]
        return r1 if abs(r1 - 0.5 * (mu0 + mu1)) <= abs(r2 - 0.5 * (mu0 + mu1)) else r2

    def posterior_s2(self, dwell_ms: float) -> float:
        if dwell_ms < 50.0:
            return 0.0
        d = min(float(dwell_ms), 600_000.0)
        x = np.array([math.log(d)], dtype=np.float64)
        p0 = float(self.pi_0 * _norm_pdf(x, self.mu_0, self.var_0)[0])
        p1 = float(self.pi_1 * _norm_pdf(x, self.mu_1, self.var_1)[0])
        return p1 / (p0 + p1 + 1e-12)


def compute_reaction_bimodality(
    n_like: int,
    n_save: int,
    n_share: int,
    n_hide: int,
    n_report: int,
    positive_user_f: Optional[Sequence[Sequence[float]]] = None,
) -> float:
    n_pos = n_like + n_save + n_share
    n_neg = n_hide + n_report
    n_tot = n_pos + n_neg
    if n_tot < 8:
        return 0.0
    p_pos = n_pos / max(n_tot, 1)
    pol_var = 4.0 * p_pos * (1.0 - p_pos)
    cos_var = 0.0
    if positive_user_f is not None and len(positive_user_f) >= 4:
        arr = np.asarray(positive_user_f, dtype=np.float64)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        unit = arr / np.maximum(norms, 1e-12)
        mean_norm = float(np.linalg.norm(np.mean(unit, axis=0)))
        cos_var = max(0.0, min(1.0, 1.0 - mean_norm))
    return max(0.0, min(1.0, 0.5 * pol_var + 0.5 * cos_var))


def compute_c_rage(
    n_reply: int,
    n_like: int,
    n_save: int,
    n_share: int,
    n_hide: int,
    n_report: int,
    positive_user_f: Optional[Sequence[Sequence[float]]] = None,
) -> float:
    n_tot_eng = n_reply + n_like + n_save + n_share + n_hide + n_report
    if n_tot_eng < 10:
        return 0.0
    r_skew = math.log((n_reply + 1.0) / (n_like + 2.0 * n_save + 5.0))
    bimod = compute_reaction_bimodality(n_like, n_save, n_share, n_hide, n_report, positive_user_f)
    raw = _sigmoid(1.15 * r_skew + 1.80 * bimod - 1.40)
    ramp = 1.0 if n_tot_eng >= 25 else (n_tot_eng - 10) / 15.0
    val = raw * ramp
    if (n_save / max(n_like + n_save, 1)) >= 0.35:
        val *= 0.5
    return max(0.0, min(1.0, val))


def is_substantive_reply(
    norm_text: str,
    author_post_simhash: int,
    reply_simhash: int,
    existing_reply_simhashes: Iterable[int],
    sybil_trust: float,
    compose_gap_ms: int,
    already_credited_for_pair: bool = False,
) -> bool:
    if already_credited_for_pair:
        return False
    if not (40 <= len(norm_text) <= 4000):
        return False
    if len(set(norm_text.split())) < 6:
        return False
    if (author_post_simhash ^ reply_simhash).bit_count() <= 3:
        return False
    for prev_sh in existing_reply_simhashes:
        if (prev_sh ^ reply_simhash).bit_count() <= 3:
            return False
    if sybil_trust < 0.20:
        return False
    if compose_gap_ms < 4000:
        return False
    return True


def compute_v_raw(
    r_s2: float,
    saved: bool = False,
    substantive_reply: bool = False,
    shared: bool = False,
    hidden: bool = False,
    reported: bool = False,
    mutual_bonus: bool = False,
) -> float:
    base = (
        0.35 * r_s2
        + 0.30 * float(saved)
        + 0.20 * float(substantive_reply)
        + 0.15 * float(shared)
        - 0.80 * float(hidden)
        - 1.50 * float(reported)
    )
    if substantive_reply and mutual_bonus:
        base = min(1.0, base + 0.05)
    return base


def compute_v_s2(v_raw: float, c_rage: float, bridge_score: float = 0.5) -> float:
    return float(v_raw) * (1.0 - 0.65 * float(c_rage) * (1.0 - float(bridge_score)))


def detect_doomscroll_circuit_breaker(session_events: Sequence[Dict[str, float]]) -> bool:
    if len(session_events) < 15:
        return False
    tail6 = session_events[-6:]
    tail8 = session_events[-8:]
    mean_r_s2 = sum(float(e.get("r_s2", 0.0)) for e in tail6) / 6.0
    any_delib = any(
        e.get("saved") or e.get("shared") or e.get("substantive_reply") for e in tail8
    )
    return mean_r_s2 < 0.22 and not any_delib


def _unit_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        out = np.zeros_like(v, dtype=np.float32)
        out[0] = 1.0
        return out
    return (v / n).astype(np.float32)


@dataclass
class DualMemoryState:
    u_slow: np.ndarray
    u_fast: np.ndarray
    e_pivot: float = 0.0
    last_ts_ms: int = 0
    tau_fast: float = 900.0
    eta_fast: float = 0.90
    eta_slow: float = 0.015
    gamma_p: float = 0.75
    k_g: float = 3.5
    theta_g: float = 1.35

    def step(self, v_item: np.ndarray, w_s2: float, ts_ms: int) -> Tuple[np.ndarray, float]:
        dt_sec = 0.0 if self.last_ts_ms <= 0 else max(0.0, min(86400.0, (ts_ms - self.last_ts_ms) / 1000.0))
        self.last_ts_ms = ts_ms
        w = max(0.0, min(1.0, float(w_s2)))
        vi = _unit_norm(np.asarray(v_item, dtype=np.float32))

        decay = math.exp(-dt_sec / self.tau_fast)
        self.u_fast = _unit_norm(decay * self.u_fast + (self.eta_fast * w) * vi)
        surprise = max(0.0, min(2.0, 1.0 - float(np.dot(self.u_slow, vi))))
        self.e_pivot = (self.gamma_p * decay) * self.e_pivot + surprise * w
        g = _sigmoid(self.k_g * (self.e_pivot - self.theta_g))
        self.u_slow = _unit_norm((1.0 - self.eta_slow * w) * self.u_slow + (self.eta_slow * w) * vi)
        u_eff = _unit_norm((1.0 - g) * self.u_slow + g * self.u_fast)
        return u_eff, g

    def current_u_eff(self, now_ts_ms: int) -> Tuple[np.ndarray, float]:
        dt_sec = 0.0 if self.last_ts_ms <= 0 else max(0.0, min(86400.0, (now_ts_ms - self.last_ts_ms) / 1000.0))
        decay = math.exp(-dt_sec / self.tau_fast)
        e_decayed = (self.gamma_p * decay) * self.e_pivot
        g = _sigmoid(self.k_g * (e_decayed - self.theta_g))
        u_fast_decayed = _unit_norm(decay * self.u_fast + 1e-6 * self.u_slow)
        return _unit_norm((1.0 - g) * self.u_slow + g * u_fast_decayed), g


def update_cluster_load(prev_load: float, dt_sec: float, tau_rec: float = 3600.0) -> float:
    dt = max(0.0, min(86400.0, float(dt_sec)))
    return float(prev_load) * math.exp(-dt / tau_rec) + 1.0


def hill_satiation(load: float, n: int = 2, k_m: float = 3.0, beta_sat: float = 0.55) -> float:
    l_n = max(0.0, float(load)) ** n
    k_n = float(k_m) ** n
    return 1.0 - float(beta_sat) * (l_n / (k_n + l_n + 1e-12))


def boltzmann_thermostat(
    h_feed: float,
    t_min: float = 0.35,
    t_max: float = 1.40,
    gamma_h: float = 4.0,
    h_target: float = 1.85,
) -> float:
    return t_min + (t_max - t_min) * _sigmoid(gamma_h * (h_target - float(h_feed)))


def lyapunov_echo_step(
    e_prev: float,
    eta_cool: float = 0.25,
    alpha_exploit: float = 0.22,
    p_nov: float = 0.25,
    s_sat: float = 0.45,
) -> float:
    # Closed-loop echo concentration update with negative feedback + guaranteed novelty floor
    e = max(0.0, min(1.0, float(e_prev)))
    e_next = (1.0 - eta_cool) * e + alpha_exploit * (1.0 - p_nov) * e * (1.0 - s_sat * e) + 0.08 * p_nov
    return max(0.0, min(1.0, e_next))
