# 03. Mathematical Equations & Constants

## 1. Bimodal Log-Normal Dwell EM (6 Modalities)
- Censor `< 50 ms` and `> 600_000 ms`. Fit 2-component 1D GMM on `ln(d_ms)` (60 EM iterations) per modality (`short_text`, `long_text`, `image`, `thread`, `video_short`, `video_long`).
- Video completion ratio: `c = min(watch_ms / max(duration_ms, 1000), 3.0)`, censor `< 0.02` and `> 600_000 ms`, fit EM on `ln(c + 1e-3)`.
- Posterior `r_S2(d) = p_1 / (p_0 + p_1 + 1e-12)`.

## 2. System-2 Reward, Rage-Bait & Bridging
- `V_raw = 0.35*r_S2 + 0.30*I(save) + 0.20*I(substantive_reply) + 0.15*I(share) - 0.80*I(hide) - 1.50*I(report)`.
- `C_rage(i) = sigmoid(1.15 * ln((N_reply + 1)/(N_like + 2*N_save + 5)) + 1.80 * reaction_bimodality - 1.40)` with cold-start grace (`0.0` if `N_total_eng < 10`, linear ramp `10..24`, full at `>= 25`, `0.5x` if `save/(like+save) >= 0.35`).
- `bridge_score(i) = sigmoid(2.0 * b_i_zscore - 1.5 * ||f_i||_2)` from nightly 2D BMF (`reg = 0.05`).
- `V_S2 = V_raw * (1 - 0.65 * C_rage * (1 - bridge_score))`.

## 3. Dual-Memory ODE + BOCPD Gate
- `tau_fast=900.0`, `eta_fast=0.90`, `eta_slow=0.015`, `gamma_p=0.75`, `k_g=3.5`, `theta_g=1.35`.
- Clamp `dt_sec` to `[0, 86400]`; `decay = exp(-dt_sec / tau_fast)`.

## 4. Hill Satiation & Boltzmann/Lyapunov Thermostat
- `L_{u,c}(t) = L_{u,c}(t-) * exp(-dt/3600) + 1`, `Phi_sat = 1 - 0.55 * (L^2 / (9 + L^2))`.
- `T_u = 0.35 + 1.05 * sigmoid(4.0 * (1.85 - H_feed_u))`.

## 5. SybilRank, OGL, FaX-pDPP, Bandit & OPE
- SybilRank: `ceil(log2(|V|))` power iterations from verified seeds -> `T_v in [0.01, 1.0]`.
- `OGL(i) = sum_c ln(1 + sum_{v in c} w_S2 * T_v * w_oog(d))` (`0.05/0.50/1.00`).
- SimHash-64 dedup (`Hamming <= 3`), author cap `<= 2` per 20 items, FaX Cholesky pDPP (`+1e-6` jitter), Novelty Bandit slots `{4,8,12,16,20}` (clamped `[4,6]` = `20%-30%`), 2% uniform random slice, SNIPS/DR + `ESS >= 0.35 * N`.
- mSPRT (`alpha=0.01`, `n_min=250`): `tau_sq = 4e-4` (`V_S2`, `p_nov`) and `1e-4` (`R_doom`).
