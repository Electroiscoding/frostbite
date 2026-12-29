---
trigger: model_decision
description: Use when implementing or tuning Frostbite scoring constants, healthy-debate vs. rage-bait detection, Boltzmann thermostat, mSPRT variance, micro-model training hyperparameters, Day-0 bootstrap, .fbm binary bundles, Ed25519 trust anchors, Landlock/seccomp sandboxing, or optional Phase-4 ternary Mamba-2 auto-upgrade.
---

# FROSTBITE COMPLETE CONSTANTS, HYPERPARAMETERS & BINARY CONTRACTS

## 1. Healthy-Debate vs. Rage-Bait Constants & Exact Filters
- **`C_rage(i)` logistic parameters:** `kappa_1 = 1.15`, `kappa_2 = 1.80`, `kappa_0 = 1.40`.
  - Input ratio: `r_skew = ln((N_reply + 1.0) / (N_like + 2.0 * N_save + 5.0))`.
- **`reaction_bimodality(i) in [0.0, 1.0]` (no LLM required):**
  - Collect per-user signed interaction polarity `s(u, i) in {-1, +1}` among users who interacted with `i`: `+1` for `{like, save, share}`, `-1` for `{hide, report}`, and `0.0` for replies without a positive action.
  - Compute **2D-BMF cross-camp split** using fitted user polarity vectors `f_u in R^2` (from nightly BMF): `cos_var = 1.0 - ||mean(f_u / ||f_u|| for positive u)||_2` for `N_pos >= 4`, else `0.0`.
  - Combine: `reaction_bimodality(i) = clip(0.5 * (4.0 * p_pos * (1.0 - p_pos)) + 0.5 * cos_var, 0.0, 1.0)` when `N_total_eng >= 8`, where `p_pos = (N_like + N_save + N_share) / max(N_like + N_save + N_share + N_hide + N_report, 1)`.
- **Cold-Start Grace Window (anti-pile-on fairness):**
  - If `N_total_eng < 10`, clamp `C_rage(i) = 0.0`.
  - Between `10 <= N_total_eng < 25`, linearly ramp penalty weight `(N_total_eng - 10) / 15.0`.
  - Full `C_rage(i)` activates at `N_total_eng >= 25`.
  - For factual corrections ratioed early: if `N_save / max(N_like + N_save, 1) >= 0.35`, multiply `C_rage(i)` by `0.5`.
- **`bridge_score(i) in [0.0, 1.0]` from nightly 2D BMF (`f_u, f_i in R^2`, `reg = 0.05`):**
  - `bridge_score(i) = sigmoid(2.0 * b_i_zscore - 1.5 * ||f_i||_2)`, defaulting to `0.5` until `N_total_eng >= 15` across `>= 2` Louvain clusters.
- **`substantive_reply` behavioral filter (LLM-free):**
  - Qualifies as `1` ONLY if ALL hold: (a) normalized char length `>= 40` and `<= 4000`, (b) unique whitespace-token count `>= 6`, (c) not an exact/SimHash-64 (`<= 3`) copy of author's post or another reply on the same thread, (d) account `SybilRank trust T_v >= 0.20`, (e) reply dwell/compose gap `>= 4,000 ms`, (f) mutual engagement bonus (`+0.05` capped at `1.0`) if thread author or a different cluster replies back or saves it. Caps per `(user, post)` at `1` substantive reply credit.

## 2. Boltzmann Thermostat, Hill Satiation & Doomscroll Defaults
- **Boltzmann Thermostat:** `T_min = 0.35`, `T_max = 1.40`, `gamma_H = 4.0`, `H_target = 1.85 nats`.
- **Hill Satiation:** `n = 2`, `K_m = 3.0`, `beta_sat = 0.55`, `tau_rec = 3600.0 s`.
- **Doomscroll Circuit Breaker (live serving):** Trigger when session length `>= 15` items AND trailing 6-item mean `r_S2 < 0.22` AND `0` saves/shares/substantive replies in trailing 8 items. Raise `T_u` toward `T_max`, inject high-`bridge_score` / high-`V_S2` items, cap prefetch burst to `10`.

## 3. Exact Anytime-Valid mSPRT Canary Parameters
- `Lambda_n = sqrt(v_n / (v_n + n * tau_sq)) * exp((n^2 * tau_sq * delta_n^2) / (2 * v_n * (v_n + n * tau_sq)))`
- `p_av(n) = min_{k <= n} (1.0 / max(Lambda_k, 1e-12))` (clamped `[0.0, 1.0]`), `v_n = var_A + var_B`.
- `alpha = 0.01`, `n_min = 250` impressions per arm.
- `tau_sq`: Primary `V_S2 = (0.02)^2 = 4e-4`; Guardrail `R_doom = (0.01)^2 = 1e-4`; Guardrail `p_nov = (0.02)^2 = 4e-4`.

## 4. Micro-Model Training Hyperparameters (Cluster 2 Safe, CPU-Only)
- `Frost-Text`: AdamW (`lr=1e-3` cosine -> `1e-4`), wd `1e-4`, batch `128`, epochs `3` (Day-0 `12`), VICReg (`25,25,1`), `lambda_ewc=50.0`.
- `Frost-Embed` + `Frost-Retrieve`: AMSGrad (`lr=2e-3` QR / `1e-3` MLP), wd `1e-5`, batch `256` (fixed), epochs `4` (Day-0 `15`), 255 in-batch + 128 OOB (`log Q'`, `temp=0.07`, clip `1.0`), `lambda_ewc=100.0`.
- `Frost-Rank`: AdamW (`lr=8e-4 -> 8e-5`), wd `1e-4`, batch `64` slates (`20` items), epochs `5` (Day-0 `20`), `0.7*LambdaLoss + 0.3*NeuralNDCG@20` (`clip IPS <= 10.0`), `lambda_ewc=80.0`.
- `Frost-Vision`: AdamW (`lr=1.5e-3 -> 5e-5`), wd `1e-4`, batch `32`, epochs `25` distill / `3` nightly, `lambda_ewc=60.0`.
- **Minimum-Activity Gate:** Skip neural retraining if `new_s2_events_24h < 200`. Early-days (`<50` users or `<500` events): run every `72 h`, switch to `24 h` at `>= 500` events.

## 5. Day-0 Cold-Start Bootstrap Protocol
- **Stage B0 (`0–49` posts or `<200` events):** `Frost-Text` runs deterministic SipHash-2-4 TF-IDF-style weighted bag projections (`32 -> 64`, fixed orthogonal random projection, unit-norm). Fallback score: `0.45*recency + 0.30*sim + 0.15*0.5 + 0.10*novelty`.
- **Stage B1 (`>=50` posts, `<500` events):** Self-supervised `Frost-Text` VICReg on non-overlapping 60%-span crops + caption/dense_summary + consecutive same-author posts.
- **Stage B2 (`>=500` events, `>=20` users):** Full proprietary activation (`Frost-Embed`, `Frost-Retrieve`, `Frost-Rank`) after parity `<1e-3`, `Recall@10 > 3x` random, `effective_rank >= 36/64`.

## 6. Exact `.fbm` Binary Bundle Specification (128-Byte Header, 64B Aligned)
- `0..8`: Magic `b"FBMV0001"`
- `8..12`: `format_version` (`u32 = 1`)
- `12..16`: `model_kind` (`u32`: `1=Text, 2=EmbedQR, 3=Retrieve, 4=Rank, 5=Vision, 6=ByteMamba, 7=FullBundle`)
- `16..24`: `space_version_id` (`u64`)
- `24..32`: `created_unix_ms` (`u64`)
- `32..36`: `tensor_count` (`u32`)
- `36..40`: `flags` (`u32`: bit0=`int8_sym`, bit1=`ternary_158`, bit2=`aligned_64B`)
- `40..48`: `payload_len_bytes` (`u64`, total file `<= 5_242_880`)
- `48..52`: `header_crc32c` (`u32`)
- `52..56`: `payload_crc32c` (`u32`)
- `56..120`: `ed25519_sig` (`[u8; 64]` over `[0..56] || [120..128+payload_len]`)
- `120..128`: `reserved_zero` (`u64 = 0`)

## 7. Cryptographic Trust Anchor & Sandbox Fallback
- `scripts/keygen_trust_anchor.py`: generates Ed25519 keypair; public key hex in `constitution/trust_anchor.json`.
- If unrooted Termux blocks `chattr +i` / Landlock / seccomp, enforce `chmod 0444`, runtime Ed25519 verification on every boot/reload, AST allowlist + `ulimit`, log `SANDBOX_DEGRADED_NO_LANDLOCK`, and restrict evolution to safe hyperparameter mutations only.

## 8. Optional Phase-4 `Frost-Byte` (1.58-bit Ternary Mamba-2)
- Disabled until `total_text_posts >= 10_000` AND `total_s2_events >= 50_000`.
- 4-block byte-level (`d_model=128`, `<= 2.0 MB` `.fbm`), auto-promotes ONLY if beating `Frost-Text + C_rage` F1 by `>= +0.04` across 3 seeds with `< 50 ms/post` ingest and `mSPRT` canary pass.
