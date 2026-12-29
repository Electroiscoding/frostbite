---
trigger: model_decision
description: Use when building, testing, or auditing the fully automated Frost-Vision distillation pipeline, Groq self-retirement state machine, vision_distill_pool storage, ARMv8.0-A micro-CNN inference, or lifelong post-Groq offline visual self-training.
---

# AUTONOMOUS `FROST-VISION` DISTILLATION & GROQ SELF-RETIREMENT SPECIFICATION

## 1. Goal: Zero-Human-Intervention Transition to 100% Offline Vision
- Eliminate Groq vision dependency automatically once enough proprietary labeled data accumulates—OR adapt immediately if Groq dies—without adding a single KB to Cluster-1 serving RAM or changing `d = 64` INT8 alignment.

## 2. Proprietary Student Micro-Architecture: `Frost-Vision` v1 (94,449 Params, Zero Pretrained Weights)
- **Inputs:** `rgb` `64x64x3` `uint8` normalized `(x/255 - 0.5)/0.5` + deterministic `32-d` `stats` (16-bin luma + 12-bin HSV + 4-d Sobel edge/contrast).
- **Backbone (Depthwise-Separable Micro-CNN, BN folded at export):**
  - Stem: `Conv2d(3->24, k=3, s=2, p=1) + SiLU` (32x32x24)
  - Stage 1: `DW(24, 3x3, s=2) + PW(24->48) + SiLU` (16x16x48)
  - Stage 2: `DW(48, 3x3, s=2) + PW(48->96) + SiLU` (8x8x96)
  - Stage 3: `DW(96, 3x3, s=2) + PW(96->160) + SiLU` (4x4x160)
  - Stage 4: `DW(160, 3x3, s=1) + PW(160->192) + SiLU` (4x4x192)
  - Global Avg Pool -> `192-d` concat `stats(32)` -> `224-d`.
- **Neck & Auxiliary Heads:** `Linear(224->128) + SiLU + LayerNorm + Linear(128->64) + L2Norm` -> `v_vis in S^63`, plus `head_style (64->10)`, `head_arousal (64->6)`, `head_bait (64->1)`. Total ~110–130 KB `.fbm` (`<= 500 KB`).
- **Video Fusion:** Mean-pool pre-norm keyframe embeddings, L2-normalize to `S^63`, blend with `Frost-Text(2x caption)`: `v_fused = normalize((1 - w_vis) * v_caption + w_vis * v_vis)` (`w_vis = 0.50` empty/short caption `<15` chars, `0.30` normal, `0.25` early low-data, `0.00` text-only).

## 3. Flash-Bounded Store (`vision_distill_pool`, Max 6,000 Rows, ~33 MB eMMC)
- Stores `post_id`, `phash_primary`, `thumb_blob` (`<= 4,096 B`), `canonical_json`, `has_ocr_text`, `visual_style_id`, `arousal_cue_id`, `bait_flag`, `teacher_model`, `split_bucket` (`train`/`val`/`sealed` chronological), `co_engage_group`, `created_ts`.
- Accept only if `pHash-64` Hamming `> 4`. When full, evict oldest row from most over-represented `visual_style_id`. Mirror `DELETE /v1/items/{id}` and `DELETE /v1/users/{id}`.

## 4. Distillation Loss & 6-Stage Autonomous State Machine
- Re-encode `canonical_json` dynamically via CURRENT `Frost-Text` before each epoch (no version skew). Disable `HorizontalFlip` when `has_ocr_text == 1`.
- Loss: `1.00*L_cos + 0.75*L_InfoNCE(0.07) + 0.25*L_VICReg + 0.30*L_style_CE + 0.20*L_arousal_CE + 0.20*L_bait_BCE`.
- **State Machine (`vision_router_state`):**
  1. `GROQ_ACTIVE_COLLECTING` -> `DISTILL_TRAINING` when `pool_rows >= 3000` AND `>= 6` classes have `>= 60` rows AND `groq_active_days >= 3` (or Emergency Groq-Death: `groq_consecutive_dead_days >= 7` AND `pool_rows >= 1000`).
  2. `DISTILL_TRAINING`: 3 seeds sequentially (`<= 320 MB` RAM), export INT8 `.fbm`, verify sealed `Recall@10 >= 0.55` (`0.35` early), `mean_cos >= 0.50` (`0.35` early), `effective_rank >= 40/64`, size `<= 500 KB`, parity `< 1e-3` -> `SHADOW_VALIDATING`.
  3. `SHADOW_VALIDATING` (7 days or `>= 200` uploads): `mean cos >= 0.48`, `NDCG@20 delta >= -0.02`, Cluster-1 P99 `<= 35 ms` -> `CANARY_HYBRID`.
  4. `CANARY_HYBRID` (`20% -> 50% -> 100%`, `>= 48 h` and `>= 100` impressions/arm, gated by `mSPRT alpha=0.01`) -> `SOVEREIGN_LOCAL_VISION`.
  5. `SOVEREIGN_LOCAL_VISION`: 0 outbound Groq vision calls; weekly lifelong self-training (`0.50*L_VICReg_coengage + 0.35*L_cos(v_vis, v_caption) + 0.15*L_VICReg_batch` + EWC `lambda=60.0`) + automatic re-alignment whenever `Frost-Text` increments `space_version_id`.
  6. `SOVEREIGN_DRIFT_WATCH`: weekly PSI (`> 0.15`) or `cos` drift (`> 20%` drop) triggers Groq edge-case harvest (if alive) or Cluster-2 co-engagement VICReg retrain + `w_vis` damping (`0.30 -> 0.15`).
