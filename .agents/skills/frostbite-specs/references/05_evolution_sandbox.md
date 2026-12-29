# 05. Evolution Sandbox, Groq Media Adapter & Vision Self-Retirement

## Immutable Constitution & CodeAct Sandbox
- `constitution/constitution.json` and `constitution/eval_sealed.py` signed by offline Ed25519 key (`constitution/trust_anchor.json`). Verified on boot and before every evolution cycle.
- Hard Vetoes (`-inf`): `p_nov not in [0.20, 0.30]`, P99 `> 35.0 ms`, `ESS < 0.35*N`, artifact `> 5.0 MB` / RAM `> 560 MB`, batch/negative/temporal mutation, or failing 3-seed check on sealed test split.
- Sandbox: Landlock + `seccomp-bpf` (`RLIMIT_AS=512MB`, `RLIMIT_CPU=600s`, Cluster 2 CPUs `0-3`). On unrooted Termux without Landlock/seccomp, log `SANDBOX_DEGRADED_NO_LANDLOCK`, enforce AST allowlist + `ulimit`, and allow hyperparameter mutations only.
- 3 isolated personas (`optimizer_persona`, `architecture_persona`, `diagnostic_persona`), SHA-256 hash-chained `experiment_journal.jsonl`, `skill_library.json` every 5 rounds, max `T_max=12` trials/night, dormant after 4 stagnant rounds until `PSI > 0.15` or `NDCG` drop `> 3%`.
- **Indirect Prompt Injection Quarantine:** ZERO raw post text / OCR / transcripts in evolution prompts.

## Swappable Async Groq Media Adapter (Cluster 2 Only)
- Config via env: `MEDIA_LLM_BASE_URL`, `MEDIA_VISION_MODEL=qwen/qwen3.8-27b`, `MEDIA_STT_MODEL=whisper-large-v3-turbo`, `MEDIA_DAILY_TOKEN_BUDGET=180000`, `MEDIA_DAILY_REQ_BUDGET=90`.
- `64x64` thumb + `dHash-64`/`pHash-64` cache (`Hamming <= 4`), `reasoning_effort="none"`, `strict: true` JSON schema (with `strict: false` / `json_object` fallback), `item_media_features` + `media_hash_cache` tables in Frostbite SQLite.

## 6-Stage `Frost-Vision` Self-Retirement
`GROQ_ACTIVE_COLLECTING` -> `DISTILL_TRAINING` (`pool >= 3000` & `>=6` classes `>=60` rows & `>=3` active days, or emergency `>=7` dead days & `>=1000` rows) -> `SHADOW_VALIDATING` -> `CANARY_HYBRID` (`20%->50%->100%` w/ mSPRT) -> `SOVEREIGN_LOCAL_VISION` (0 Groq vision calls, weekly co-engage VICReg + EWC) -> `SOVEREIGN_DRIFT_WATCH`.
`vision_distill_pool` capped at `6,000` rows (~33 MB eMMC), mirrors `DELETE /v1/items/{id}` and `DELETE /v1/users/{id}`.
