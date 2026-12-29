# Frostbite Locked System Specification (`SPEC.md`)

**Status:** Locked via `/grill-me` (Phase 1)  
**Target Sibling Repo:** `/home/soham/Documents/antigravity/frostbite`  
**Protected Production Repo:** `/home/soham/Documents/antigravity/cool-bohr` (read-only except approved `<120`-line Hexagonal UDS adapter seam)

---

## 1. Locked Operational & Architectural Decisions

1. **Redmi 9i Runtime & Privilege Mode:**
   - **Unrooted Termux (`armv8l` 32-bit userland, `clang++`/`g++` C++17 + ARMv8.0 NEON):**
     - Compile flags: `-O3 -march=armv8-a -mfpu=neon-vfpv4` on `armv8l` (or `-O3 -mcpu=cortex-a53` on `aarch64`). Strictly zero `sdot`/`udot`/`fmlal` instructions (`SIGILL` prevention).
     - File protection: `chmod 0444` on `constitution.json`, `eval_sealed.py`, and `trust_anchor.json` + runtime Ed25519 signature verification on every boot and bundle reload.
     - CodeAct sandbox fallback: when unrooted Android blocks Landlock/seccomp syscalls, log `SANDBOX_DEGRADED_NO_LANDLOCK`, enforce strict Python AST allowlist + `RLIMIT_AS=512MB` + `RLIMIT_CPU=600s` + Cluster 2 affinity (`0-3`), and restrict evolution to safe hyperparameter mutations only.
     - Survival hardening: `termux-wake-lock`, MIUI battery exemption + Recents padlock, ADB `max_phantom_processes 2147483647`, and `thermal_guard.sh` (`52°C/42°C` pause + `ef_search=32`; `62°C/46°C` survival fallback).

2. **Day-0 Cold-Start Behavior (`< 50` posts or `0` user history):**
   - **Stage B0 (`0–49` posts or `< 200` events):** `Frost-Text` runs deterministic keyed SipHash-2-4 TF-IDF-style bag projections (`32 -> 64` fixed orthogonal random projection, unit-norm). Ranking uses `0.45 * recency_decay + 0.30 * sim_score + 0.15 * bridge_default(0.5) + 0.10 * novelty_boost`. Never returns empty feeds when catalog `> 0`.
   - **Stage B1 (`>= 50` posts, `< 500` events):** Self-supervised `Frost-Text` VICReg on non-overlapping 60%-span crops + caption/dense_summary + consecutive same-author posts.
   - **Stage B2 (`>= 500` events, `>= 20` users):** Full proprietary activation (`Frost-Embed`, `Frost-Retrieve`, `Frost-Rank`) after parity `< 1e-3`, `Recall@10 > 3×` random, and `effective_rank >= 36/64`.

3. **Telemetry Retention, eMMC Endurance & Privacy:**
   - **30-day rolling raw event retention** in Frostbite SQLite WAL (`PRAGMA journal_mode=WAL`, `synchronous=NORMAL`, `wal_autocheckpoint=256`, single-writer ring buffer flushing every `5 s` or `512` events).
   - **25,000-row stratified replay buffer** (`50%` last 7d, `30%` 7–30d, `20%` >30d evergreen).
   - **`vision_distill_pool`:** Hard cap `6,000` deduplicated rows (`~33 MB` eMMC), `pHash-64` Hamming `> 4`, class-balanced eviction.
   - **Right-to-be-Forgotten (`DELETE /v1/users/{id}`):** Purges RAM vectors, LRU caches, replay buffer, `vision_distill_pool`, and SQLite user rows within `60 s`.
   - **ENOSPC Floor:** Refuse non-critical telemetry with `HTTP 507` if free disk `< 64 MiB` and run emergency retention GC.

4. **Media Ingest & Autonomous Vision Self-Retirement:**
   - **Cluster-2 Async Groq Media Bootstrap:** Public image/video posts (when `allow_external_media_ai == true` and key present) are enriched asynchronously on Cluster 2 via `qwen/qwen3.8-27b` (`reasoning_effort="none"`, `strict: true` JSON schema with fallback) and `whisper-large-v3-turbo` (`<= 180K` TPD / `90` RPD budget, `pHash-64` cache).
   - **Automatic Self-Retirement:** 6-stage state machine (`GROQ_ACTIVE_COLLECTING -> DISTILL_TRAINING -> SHADOW_VALIDATING -> CANARY_HYBRID -> SOVEREIGN_LOCAL_VISION -> SOVEREIGN_DRIFT_WATCH`) distills the 94,449-param `Frost-Vision` micro-CNN and retires outbound Groq vision calls permanently (or triggers early retirement after `>= 7` dead Groq days with `>= 1,000` rows).

5. **Cryptographic Trust Anchor:**
   - `scripts/keygen_trust_anchor.py` generates an Ed25519 keypair: `constitution/trust_anchor.json` stores ONLY the public key hex (committed), while `signing_key.pem` stays `chmod 0400` outside agent evolution scope.

---

## 2. Milestone Execution Roadmap (`Phase 2 -> Phase 4`)
- **Milestone 1:** Frostbite Core Math (`Dwell EM`, `C_rage` + `bridge_score` + `substantive_reply`, `Benna-Fusi ODE + BOCPD`, `Hill Satiation`, `Boltzmann/Lyapunov`, `SybilRank + OGL + 2D BMF`, `FaX-pDPP + Bandit + OPE/ESS`, `mSPRT`) + SQLite WAL + Lock-free Ring Buffer + `FBMV0001` Binary Bundle & Ed25519 Trust Anchor.
- **Milestone 2:** C++17 ARMv8.0-A NEON `frostbite-serve` UDS Daemon (`POST /v1/rank`, `/v1/events/batch`, `/v1/items/upsert`, `DELETE /v1/items/{id}`, `DELETE /v1/users/{id}`, `/v1/health`, XFetch+Singleflight, `HNSW-SQ8` w/ diversity trimming, Immutable Pagination Snapshots, `objdump` opcode gate).
- **Milestone 3:** Proprietary From-Scratch Micro-Model Trainer (`Frost-Text`, `Frost-Embed`, `Frost-Retrieve`, `Frost-Rank`, `EWC`, Native-vs-Python Parity `< 1e-3`) + Async Groq Media Adapter + `Frost-Vision` 6-Stage Autonomy Engine.
- **Milestone 4:** Minimal `<120`-line `cool-bohr` Hexagonal UDS Adapter + Circuit Breaker + Outbox + Lossless Fallback (requires explicit Implementation Plan approval before touching `cool-bohr`).
- **Milestone 5:** Sandboxed Autonomous Evolution (`3` personas, SHA-256 `experiment_journal.jsonl`, `skill_library.json`, `eval_sealed.py` Red-Team gates, `mSPRT` canary, `Frost-Byte` Mamba-2 gate).
- **Milestone 6:** Redmi 9i Ops & Chaos Suite (`setup_survival.sh`, `thermal_guard.sh`, `run_nightly.sh` tests, `50x SIGKILL` WAL crash fuzzing, `10K`-req P99 `<= 35 ms` replay).
