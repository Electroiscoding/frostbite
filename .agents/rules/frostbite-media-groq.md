---
trigger: model_decision
description: Use when implementing or testing image/video ingestion, async Groq vision/audio-to-text extraction, perceptual hashing cache, Frost-Text multimodal fusion, video completion-ratio EM signals, or cloud-provider outage/deprecation fallbacks.
---

# ASYNC MEDIA-TO-TEXT INGEST SPECIFICATION (SWAPPABLE GROQ ADAPTER -> FROST-TEXT)

## 1. Placement & Privacy
- Runs **strictly asynchronously on Cluster 2** (CPUs 0–3, `nice -n 15`). ZERO Groq calls on `/v1/rank`, Cluster-1 worker threads, or `python/frostbite_evolve/`.
- Hot-path dimension remains `d = 64` (64-byte INT8 L1d cache line).
- **Resize Rule:** Prefer pre-resized thumbnails (`<= 768 px` longest edge, JPEG q75) or up to 3 video keyframes + optional compressed audio snippet.
- **Privacy Gate:** Skip Groq completely for non-public posts or when `allow_external_media_ai == false` (`media_status = "skipped_privacy"`).

## 2. Swappable Provider Config
Read exclusively from env/config:
- `MEDIA_LLM_BASE_URL` (default: `https://api.groq.com/openai/v1`)
- `MEDIA_VISION_MODEL` (default: `qwen/qwen3.8-27b`)
- `MEDIA_STT_MODEL` (default: `whisper-large-v3-turbo`)
- `MEDIA_LLM_API_KEY` (optional; if empty, operate in `local_only` mode with zero errors)
- `MEDIA_LLM_ENABLED` (`true` | `false`)
- `MEDIA_DAILY_TOKEN_BUDGET` (`180000`), `MEDIA_DAILY_REQ_BUDGET` (`90`), `MEDIA_TIMEOUT_SEC` (`20`), `MEDIA_ALLOW_DISTILL_LABELING` (`true` | `false`)
- Probe `GET {MEDIA_LLM_BASE_URL}/models` on boot and once nightly. On `404`/`model_decommissioned`/`401`/`403`, flip circuit to `DEGRADED_MODEL_MISSING` (or `DEGRADED_AUTH_DEAD`) and increment `groq_consecutive_dead_days`.

## 3. Exact Ingest Order & Pre-Groq Perceptual Hash Cache
1. Create canonical `64x64` RGB WebP/JPEG (`<= 4 KB`) AND compute `dHash-64` + `pHash-64` (for videos: 3 keyframes at `10%, 50%, 85%`, deduplicating Hamming `<= 2`).
2. Consult `vision_router_state`: if `SOVEREIGN_LOCAL_VISION`, encode locally via `Frost-Vision` (`0` Groq vision calls).
3. Query `media_hash_cache` for exact SHA-256 or `pHash-64` Hamming `<= 4`. On hit: reuse `canonical_json` (`0` Groq tokens), flag `is_visual_repost = true`.
4. Immediate baseline index: encode raw caption via `Frost-Text` (`media_status = "pending"`).
5. Pre-flight caps: inline base64 `<= 3.5 MB`, max 3 images/keyframes, STT only if audio exists, `>= 3 s`, `<= 24 MB`, daily audio quota `<= 6,500 s/day`.
6. Groq Vision call: `reasoning_effort: "none"`, `response_format` JSON Schema `strict: true` (fallback to `strict: false` / `json_object` + local validator), `temperature: 0.1`, `max_completion_tokens: 260`, max 3 jittered retries on `429`.
7. Sanitize all strings (`ocr_text`, `audio_transcript`, `dense_summary`, tags), fuse `2x user_caption + 1x dense_summary + 1x subjects/actions/setting/visual_style + 1x ocr_text (<=512 B) + 1x audio_transcript (<=1024 B)` (capped `4,096 B`), recompute `Frost-Text` vector (`R^64`), and stage novel `pHash > 4` pairs into `vision_distill_pool`.

## 4. Strict Quarantine & SQLite Tables (Frostbite DB ONLY)
- `arousal_cue` and `has_face_or_text_bait` are weak numeric features ONLY. ZERO bytes of `dense_summary`, `ocr_text`, or `audio_transcript` may EVER enter CodeAct self-evolution prompts.
- Tables: `item_media_features` and `media_hash_cache` in Frostbite SQLite DB.

## 5. Video 5th EM Modality
- Extend `/v1/events/batch` optional fields: `watch_ms`, `duration_ms`, `replay_count`, `audio_muted`.
- Effective completion ratio: `c = min(watch_ms / max(duration_ms, 1000), 3.0)`.
- Censor `< 0.02` completion and `> 600_000 ms`. Fit 2-component 1D Log-Normal EM on `ln(c + 1e-3)` separately for short (`<= 60 s`) and long (`> 60 s`) videos.
