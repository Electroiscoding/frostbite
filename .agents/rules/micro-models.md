---
trigger: glob
globs: "python/frostbite_train/**, crates/frostbite-serve/src/models/**"
description: Proprietary zero-pretrained-weights micro-model architectures, training objectives, quantization parity, HNSW-SQ8 diversity-trimming fix, and EWC continual learning.
---

# PROPRIETARY MICRO-MODEL ZOO (100% FROM SCRATCH)

## 1. Zero-Pretrained-Weights Enforcement
- No Hugging Face `transformers`, `timm`, `gensim` pretrained vectors, or external embedding APIs on `/v1/rank` or evolution.
- All text preprocessing MUST run strict Unicode sanitization before feature extraction: strip invisible/zero-width/bidi control characters (`Cf`/`Cc`/`Mn`), normalize NFKC, map confusable homoglyphs, and lowercase.

## 2. Model Specifications & Bit-Exact Parity
- **`Frost-Text` (Vocabulary-Free Keyed Subword Encoder):**
  - Extract boundary-marked char 3, 4, 5-grams (`^word$`). Hash each n-gram via keyed SipHash-2-4 (128-bit secret deployment key) mod `B = 16,384` (defeats HashDoS).
  - Weighted log-saturation pooling (`w=10` for 5-gram, `5` for 4-gram, `1` for 3-gram; `log(1 + count)`), lookup 32-d INT8 bucket table, 2-layer MLP (`32 -> 64 -> 64`) -> unit-norm `R^64`.
  - Train via VICReg (`lambda_inv=25, mu_var=25, nu_cov=1`) on co-engaged post pairs to prevent dimensional collapse.
- **`Frost-Embed` (QR Compositional ID Tables):**
  - Map `id -> (id // m, id % m)` into two compact tables `W_q, W_r` (`m = 1024`), combined via element-wise product `W_q[q] * W_r[r]`, trained with AMSGrad/AdamW.
- **`Frost-Retrieve` (Asymmetric Two-Tower):**
  - Query Tower (`144 -> 96 -> 64`, 20,128 params = 19.7 KB INT8, L1d resident): inputs `u_slow(64) || u_fast(64) || ctx(16)`.
  - Item Tower (`128 -> 96 -> 64`, async write-time): inputs `text_vec(64) || qr_author(32) || meta_age(32)`.
  - CRITICAL: Zero cross-features between Query and Item towers. Both output L2-normalized unit vectors (`||v||_2 = 1`) + 64-bit sign hash (`bit_k = 1 if v_k >= 0 else 0`).
  - Train with Mixed Negative Sampling (in-batch + uniform OOB), corrected `log Q'(d)` logit subtraction, and Example Age = `t_max - t_event` (set `Example Age = 0` at serving time).
  - **Version Atomicity:** Query Tower weights and HNSW item embeddings share an immutable `space_version_id`; never serve a mismatched query tower against an older index.
- **`Frost-Index` (HNSW-SQ8 + Binary Coarse Filter):**
  - Store 64-dim INT8 vectors aligned to 64 bytes (`M = 16`, `ef_construction = 128`, `ef_search = 64`).
  - **MANDATORY DIVERSITY-TRIMMING FIX:** When inserting reverse edges causes an existing node's neighbor list to overflow `M_max`, ALWAYS apply the diversity heuristic (never distance-only truncation, which disconnects dense clusters and caps recall at 0.70). Maintain tombstones and compact asynchronously when tombstone ratio `> 15%`.
- **`Frost-Rank` (L1d-Resident LTR Sorter):**
  - Micro-MLP (`32 -> 64 -> 32 -> 1`, 4,225 params = 4.1 KB INT8) trained with IPS-weighted LambdaLoss + NeuralNDCG@20.
- **Quantization & Parity Test:**
  - Export models to `.fbm` binary bundle (128-byte header + CRC32C + Ed25519 signature + 64B-aligned INT8 tensors + per-channel scales).
  - Every export MUST pass a native-vs-Python parity test asserting max absolute logit diff `< 1e-3` across 1,000 golden inputs before atomic swap reload.
- **Nightly Continual Learning (EWC):**
  - Compute empirical Fisher diagonal `F_k` over 1,000 validation batches, normalize `[0, 1]`, decay previous `F_k` by `0.8`, and add `0.5 * lambda_ewc * sum(F_k * (theta - theta_star)^2)` with a 25,000-sample stratified replay buffer.
