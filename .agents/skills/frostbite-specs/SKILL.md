---
name: frostbite-specs
description: Deep engineering reference tree for Frostbite (IPC contracts, Redmi 9i NEON/SQLite WAL, math equations, micro-models, autonomous evolution sandbox, and edge-case verification gates). Read individual reference files on demand.
---

# Frostbite Engineering Specifications

Consult ONLY the reference file needed for your active vertical slice:

1. `references/01_ipc_contract.md` — Hexagonal `cool-bohr` <-> `frostbite` UDS v1 endpoints, JSON/MsgPack schemas, Circuit Breaker, Transactional Outbox, and Pagination Snapshots.
2. `references/02_redmi9i_neon_sqlite.md` — ARMv8.0-A / `armv8l` NEON intrinsics, Cluster 1/2 CPU pinning, memory arenas, SQLite WAL PRAGMAs, single-writer ring buffer, and thermal/battery survival.
3. `references/03_math_equations.md` — Bimodal Log-Normal EM (6 modalities incl. video), `C_rage` + `bridge_score` + `substantive_reply`, Benna-Fusi Dual-Memory ODE + BOCPD, Hill satiation, Boltzmann/Lyapunov, SybilRank/OGL, FaX-pDPP + LinUCB/TS Bandit, SNIPS/DR/ESS, and mSPRT.
4. `references/04_micro_models.md` — `Frost-Text`, `Frost-Embed` (QR), `Frost-Retrieve` (Two-Tower), `Frost-Index` (HNSW-SQ8 w/ diversity trim), `Frost-Rank` (LTR MLP), `Frost-Vision` (94,449-param CNN), `Frost-Byte` (1.58-bit Mamba-2), `.fbm` 128-byte binary format, EWC, and Day-0 B0->B1->B2 bootstrap.
5. `references/05_evolution_sandbox.md` — Ed25519 immutable constitution, Landlock/seccomp CodeAct sandbox + Termux fallback, 3-persona Offline Fast Loop, 5-phase Online Slow Loop, `experiment_journal.jsonl` hash chain, Groq media adapter, and 6-stage `Frost-Vision` self-retirement.
6. `references/06_edge_case_tests.md` — Complete executable verification matrix covering all 47 edge cases across 5 domains + Final Addendum gates.
