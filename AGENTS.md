---
description: Master invariant constitution, dual-repository isolation laws, Redmi 9i hardware physics bounds, and zero-pretrained-weights mandate for the Frostbite autonomous recommendation engine.
---

# FROSTBITE MASTER ENGINEERING CONSTITUTION (ALWAYS-ON INVARIANTS)

## CRITICAL TOP INVARIANTS (NON-NEGOTIABLE — VIOLATION = HARD FAILURE)

1. **DUAL-REPOSITORY ISOLATION (`cool-bohr` vs. `frostbite`):**
   - `cool-bohr` is the user's live production phone server repository. Treat `cool-bohr` as **STRICTLY READ-ONLY** during discovery, architecture, and Frostbite core development.
   - **NEVER** refactor, reformat, rename, upgrade dependencies, or alter database schemas inside `cool-bohr`.
   - Integration into `cool-bohr` MUST use a **Loosely Coupled Hexagonal Ports-and-Adapters / Strangler-Fig API Bridge ONLY**: one minimal adapter module + one feature-flagged route hook calling Frostbite over a local Unix Domain Socket (`SOCK_STREAM`, e.g., `/data/data/com.termux/files/usr/tmp/frostbite.sock`) with a 25 ms soft / 40 ms hard timeout, Circuit Breaker, and 100% lossless fallback to `cool-bohr`'s existing sorting logic whenever Frostbite is stopped, slow, or unreachable.
   - Every proposed diff inside `cool-bohr` MUST be presented as a standalone Implementation Plan artifact and approved by the human before editing a single byte.

2. **PROPRIETARY MODELS + TEMPORARY BOOTSTRAP MEDIA ADAPTER + AUTO-SOVEREIGNTY:**
   - NEVER import, download, or bundle Hugging Face checkpoints, sentence-transformers, pretrained word vectors, or external LLM API calls **on the hot serving path (`/v1/rank`) or inside the self-evolution loop**.
   - All ranking, retrieval, and final sovereign vision models (`Frost-Text`, `Frost-Embed`, `Frost-Retrieve`, `Frost-Rank`, `Frost-Rerank`, `Frost-Vision`, and optional Cluster-2 `Frost-Byte`) remain 100% proprietary and trained from scratch.
   - **APPROVED AMENDMENT (Ingest-Time Bootstrap Only):** Public image and video posts MAY be converted into canonical structured JSON asynchronously on Cluster 2 via a swappable OpenAI-compatible vision/audio adapter (default: Groq `qwen/qwen3.8-27b` + `whisper-large-v3-turbo`) solely to bootstrap captioning and accumulate up to 6,000 deduplicated `(64×64 thumbnail, canonical_json)` pairs.
   - **AUTOMATIC SELF-RETIREMENT ("If I Die Tomorrow"):** Once enough clean pairs accumulate (or if Groq becomes unreachable/decommissioned), the nightly orchestrator MUST automatically distill `Frost-Vision`, validate it across 3 seeds + parity + shadow + mSPRT canary gates, retire outbound Groq vision calls, and continue lifelong offline self-training via co-engagement VICReg + caption alignment + EWC. Failure of the external API MUST degrade smoothly without breaking uploads or feed serving.

3. **REDMI 9i HARDWARE PHYSICS ENVELOPE (MEDIATEK HELIO G25 / MT6762G):**
   - Target CPU: 8x ARM Cortex-A53 (**ARMv8.0-A ONLY** — NO `asimddp` SDOT, NO FP16 SIMD, NO NPU). NEVER emit ARMv8.2 `dotprod` instructions (`SIGILL` crash).
   - **Strict Cluster Pinning:** Hot serving binary (`frostbite-serve`, written in Rust or C++17 with ARMv8.0 NEON) pinned exclusively to Cluster 1 (CPUs 4–7 @ 2.0 GHz); async indexing, SQLite WAL flushes, nightly EWC/VICReg training, and Landlock/seccomp CodeAct evolution pinned exclusively to Cluster 2 (CPUs 0–3 @ 1.5 GHz).
   - **Hard Resource Ceilings:** Steady-state serving RAM `<= 240 MB`; nightly training peak `<= 560 MB`; single quantized model artifact `<= 5.0 MB`; embedding dimension `d = 64` (exact 64-byte L1d cache line in INT8); P99 serving latency `<= 35.0 ms` under thermal throttling (1.65 GHz); zero per-event SQLite commits on hot path (lock-free in-RAM ring buffer batch flush to SQLite WAL every 5 s or 512 events).

4. **SYSTEM-2 WELL-BEING & CONSTITUTIONAL SAFEGUARDS:**
   - NEVER optimize raw clicks or raw session length (System-1 addiction/doomscrolling). Optimize System-2 utility (unsupervised bimodal log-normal dwell posterior + saves/replies/shares − controversy/ratioed rage penalty) + SybilRank anti-clique Out-of-Graph Lift + 2D Bridging.
   - ALWAYS enforce the 20%–30% Novelty Corridor (target 25%: 5 of 20 feed slots via Warm-Start Contextual Bandit with exact logged propensities).
   - NEVER allow raw user post text into any self-evolution LLM/agent prompt (structural Indirect Prompt Injection quarantine).

5. **ANTI-SHORTCUT & VERIFICATION INTEGRITY:**
   - NEVER fabricate benchmark results, mock away failing integration tests, skip error checks, or claim completion without executing real test commands and inspecting live exit codes.
   - Work strictly in incremental vertical slices (1–3 files, `< 300` lines per edit cycle), updating `feature_list.json` (`passes: true` ONLY after real test pass) and `frostbite-progress.txt`, and committing cleanly to Git in the `frostbite` worktree.

## MANDATORY PHASE-0 PROTOCOL: FORENSIC ANALYSIS OF `cool-bohr`

Before designing a single API payload or writing a single line of Frostbite code:
1. Perform a **100% READ-ONLY** forensic audit of every directory and file inside `../cool-bohr`.
2. Produce `docs/COOL_BOHR_AUDIT.md` (inside `frostbite/`, NOT inside `cool-bohr/`) documenting:
   - Exact runtime language, framework, process manager, and port/socket bindings of `cool-bohr`.
   - Exact database engine, schema tables, primary key types (UUID vs `int64`), post/user/interaction fields, and existing feed-sorting entry point (file path + line numbers).
   - Exact current RAM usage, authentication middleware, pagination cursor format, and deployment scripts (Termux/systemd/Docker/native).
   - Exact minimal seam where the loosely coupled Hexagonal Adapter + Circuit Breaker will hook in with `< 120` lines of isolated code and zero schema mutations to `cool-bohr`.
3. Pause and present `docs/COOL_BOHR_AUDIT.md` as an Artifact for human verification before writing integration code.

## PROGRESSIVE DISCLOSURE MAP (READ SCOPED RULES ON DEMAND)

Do NOT bloat active context by loading unrelated specs. Consult the modular rules under `.agents/rules/` and deep specs under `.agents/skills/frostbite-specs/references/` strictly when working on their domain:
- `cool-bohr` boundary, UDS IPC, Circuit Breaker, Outbox, Pagination: @.agents/rules/cool-bohr-bridge.md
- Redmi 9i Cortex-A53 NEON, Cluster Pinning, SQLite WAL, eMMC, Android/MIUI Survival: @.agents/rules/redmi9i-silicon.md
- Dual-Memory ODE/BOCPD, Log-Normal EM, Hill Satiation, Boltzmann/Lyapunov, OGL/SybilRank, FaX-pDPP, IPS/DR: @.agents/rules/frostbite-math.md
- Proprietary Micro-Models (`Frost-Text`, QR `Frost-Embed`, Two-Tower `Frost-Retrieve`, HNSW-SQ8, L1d `Frost-Rank`, EWC/VICReg): @.agents/rules/micro-models.md
- "If I Die Tomorrow" Autonomous Evolution, CodeAct Landlock/seccomp Sandbox, Ed25519 Constitution, mSPRT Canary: @.agents/rules/evolution-constitution.md
- Missing Constants, Hyperparameters, Day-0 Bootstrap, `.fbm` Layout, `mSPRT`, Ed25519 & Optional Mamba-2: @.agents/rules/frostbite-constants.md
- Async Groq Image/Video-to-Text, `pHash-64` Cache, `Frost-Text` Fusion & Video EM: @.agents/rules/frostbite-media-groq.md
- Automated `Frost-Vision` Distillation, Groq Self-Retirement & Lifelong Offline Vision: @.agents/rules/frostbite-vision-autonomy.md

## REPOSITORY STRUCTURE (`frostbite/` ONLY)

- `crates/frostbite-serve/` — C++17 / Rust hot serving daemon (UDS HTTP/1.1 + MsgPack/JSON, XFetch + Singleflight cache, L1d NEON User Tower & LTR MLP, HNSW-SQ8 + Binary filter, FaX-pDPP + Bandit, lock-free telemetry ring buffer, atomic weight reload).
- `crates/frostbite-core/` — Shared deterministic math kernels (SipHash-2-4, SimHash-64, Dual-Memory ODE/BOCPD, Hill satiation, OGL, SybilRank, mSPRT, Ed25519 verifier).
- `python/frostbite_train/` — Offline Cluster-2 trainer (from-scratch PyTorch/NumPy micro-models, VICReg, QR embeddings, Two-Tower logQ, LambdaLoss/NeuralNDCG, EWC Fisher diagonal, INT8/Binary/Ternary `.fbm` exporter + bit-exact parity tests against native kernels).
- `python/frostbite_evolve/` — Autonomous dual-loop evolution daemon (Offline Optimizer/Architecture/Diagnostic personas + Online 5-phase canary strategist + Landlock/seccomp CodeAct runner + append-only Experiment Journal & Skill Library).
- `constitution/` — Ed25519-signed immutable `constitution.json`, `eval_sealed.py`, and `trust_anchor.json` (read-only).
- `ops/redmi9i/` — Termux / Android survival scripts (`run_nightly.sh`, wakelock, `max_phantom_processes`, thermal/battery 40–80% watchdog, SQLite WAL verifier).
- `tests/` — Unit, property-based, concurrency chaos, adversarial injection, flash power-cut, and Redmi 9i latency replay suites.

## CRITICAL BOTTOM INVARIANTS (SANDWICH ANCHOR — RE-VERIFY BEFORE EVERY EDIT)

- NEVER corrupt `cool-bohr` — read-only reconnaissance first; API-only Hexagonal UDS bridge with 25 ms/40 ms timeout + Circuit Breaker + native fallback.
- ZERO pretrained weights / ZERO cloud LLM calls on hot path — 100% proprietary micro-models trained from scratch on our data.
- ARMv8.0-A ONLY — no SDOT, 64-dim INT8 = 64-byte L1d cache line, Cluster 1 serving (`<= 240 MB` steady RAM, `<= 35 ms` P99), Cluster 2 async/training (`<= 560 MB` peak), ring-batched SQLite WAL.
- CONSTITUTIONAL IMMUTABILITY — 20%–30% novelty corridor, `ESS >= 0.35 N`, 3-seed validation, sealed temporal test split, Ed25519 signature check, zero raw user text in evolution prompts.
- ONE VERTICAL SLICE AT A TIME — real tests passing with printed command output before marking any `feature_list.json` item `passes: true`.
