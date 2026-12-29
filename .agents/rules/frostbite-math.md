---
trigger: model_decision
description: Use when implementing or testing Frostbite's mathematical scoring, dwell-time EM, dual-memory Benna-Fusi ODE + BOCPD gate, Hill satiation, Boltzmann/Lyapunov stability, SybilRank, Out-of-Graph Lift, 2D Bridging, FaX-pDPP, novelty bandits, or counterfactual IPS/SNIPS/DR/RIPS evaluation.
---

# FROSTBITE MATHEMATICAL SPECIFICATION (EXACT EQUATIONS)

## 1. Unsupervised Bimodal Log-Normal Dwell-Time EM
- Filter raw dwell `d_ms`: discard `< 50 ms` and `> 600_000 ms` (background/pocket censoring).
- Transform `x = ln(d_ms)`. Fit 2-component 1D GMM `(pi_0, mu_0, var_0)` (skip) and `(pi_1, mu_1, var_1)` (read) via 60 EM iterations nightly per content modality (`short_text`, `long_text`, `image`, `thread`, `video_short`, `video_long`).
- Compute exact Bayes cutoff `t_cut = exp(x_cut)` solving `pi_0 * N(x; mu_0, var_0) = pi_1 * N(x; mu_1, var_1)` with `mu_0 < x_cut < mu_1`.
- Online System-2 reading posterior: `r_S2(d) = p_1(ln d) / (p_0(ln d) + p_1(ln d) + 1e-12)`.

## 2. System-2 Composite Reward & Rage-Bait Suppression
- Deliberative action score: `V_raw(u,i) = 0.35*r_S2(d) + 0.30*I(save) + 0.20*I(substantive_reply) + 0.15*I(share) - 0.80*I(hide) - 1.50*I(report)`.
- LLM-free Ratioed/Controversy Index: `C_rage(i) = sigmoid(kappa_1 * ln((replies + 1) / (likes + 2*saves + 5)) + kappa_2 * reaction_bimodality - kappa_0)`.
- Final System-2 training target: `V_S2(u,i) = V_raw(u,i) * (1 - 0.65 * C_rage(i) * (1 - bridge_score(i)))`.
- Track doomscroll indicator `R_doom`: fraction of sessions exceeding System-2 span (`>25` consecutive items with declining `r_S2` and zero saves/shares).

## 3. Dual-Memory Synaptic ODE + BOCPD Mid-Trip Pivot Gate
- State per user: `u_slow` (`f32[64]`, unit norm), `u_fast` (`f32[64]`, unit norm), `E_pivot` (`f32`), `last_ts` (`i64`).
- Constants: `tau_fast = 900.0 s`, `eta_fast = 0.90`, `eta_slow = 0.015`, `gamma_p = 0.75`, `k_g = 3.5`, `theta_g = 1.35`.
- On interaction with item vector `v_i` and System-2 weight `w_S2 in [0, 1]`:
  - `decay = exp(-dt_sec / tau_fast)`
  - `u_fast = normalize(decay * u_fast + (eta_fast * w_S2) * v_i)`
  - `surprise = clamp(1.0 - dot(u_slow, v_i), 0.0, 2.0)`
  - `E_pivot = (gamma_p * decay) * E_pivot + surprise * w_S2`
  - `g = 1.0 / (1.0 + exp(-k_g * (E_pivot - theta_g)))`
  - `u_slow = normalize((1.0 - eta_slow * w_S2) * u_slow + (eta_slow * w_S2) * v_i)`
  - `u_eff = normalize((1.0 - g) * u_slow + g * u_fast)`
- Mandatory Unit Tests: (a) 1.2 s accidental tap (`w_S2 = 0.15`) MUST keep `g < 0.05` and `dot(u_eff, e_B) < 0.02`; (b) 3 consecutive System-2 actions on orthogonal topic B MUST yield `dot(u_eff, e_B) > 0.85` while `dot(u_slow, e_A) > 0.995`; (c) 12 h idle MUST restore `dot(u_eff, e_A) > 0.99`.

## 4. Hill/Michaelis-Menten Satiation & Boltzmann/Lyapunov Control
- Topic cluster exposure load `L_{u,c}(t) = L_{u,c}(t-) * exp(-dt / 3600.0) + 1.0`.
- Satiation multiplier (`n = 2`, `K_m = 3.0`, `beta_sat = 0.55`): `Phi_sat = 1.0 - beta_sat * (L^2 / (K_m^2 + L^2))`.
- Boltzmann-Gibbs feed thermostat: `T_u = T_min + (T_max - T_min) * sigmoid(gamma_H * (H_target - H_feed_u))` maintaining closed-loop Lyapunov contraction (`|df/de| < 1`).

## 5. SybilRank Anti-Clique Out-of-Graph Lift (OGL) & 2D Bridging
- Run SybilRank nightly on undirected mutual/interaction graph (`w = ceil(log2(|V|))` power iterations from aged verified anchor seeds; degree-normalize final trust into `T_v in [0.01, 1.0]`).
- OGL per post `i`: group engagements by Louvain community cluster `c`, compute `S_c = sum_{v in c} w_S2(v,i) * T_v * w_oog(d_social(v, author_i))` where `w_oog = 0.05` if `d=1` (follower), `0.50` if `d=2`, `1.00` if `d>=3`, then sum sublinearly: `OGL(i) = sum_c ln(1.0 + S_c)`.
- 2D Bridging BMF: fit `r_hat(u,i) = mu + b_u + b_i + dot(f_u, f_i)` (`f_u, f_i in R^2`) nightly; bridging score rewards high `b_i` penalized by `||f_i||_2`.

## 6. FaX Cholesky pDPP + 20%–30% Novelty Bandit + Counterfactual OPE
- Near-duplicate filter: reject any candidate within SimHash-64 Hamming distance `<= 3` of an already selected feed item.
- Run Fast Exact Greedy MAP DPP (FaX) via incremental rank-one Cholesky updates (`O(N^2 * M)`) with personalized diversity factor `alpha_u = f_u * alpha_0`.
- Reserve slots `{4, 8, 12, 16, 20}` (5/20 = 25%, strictly clamped within `[4, 6]` slots = 20%–30%) for Warm-Start LinUCB / Feel-Good Thompson Sampling probing unexplored semantic clusters; ALWAYS log exact selection propensity `pi_b(i | u, pos)` and allocate 2% uniform randomized exploration traffic for overlap positivity.
- Offline evaluation MUST compute SNIPS, Doubly Robust (DR) with clipped weights, and `ESS = (sum w)^2 / sum(w^2)`; HARD FAIL if `ESS < 0.35 * N`.
