---
trigger: model_decision
description: Use when building or auditing the autonomous "If I Die Tomorrow" dual-loop self-evolution engine, CodeAct sandbox, Experiment Journal, Skill Library, Constitutional Fitness verifier, or Anytime-Valid mSPRT canary rollout.
---

# AUTONOMOUS SELF-EVOLUTION & IMMUTABLE CONSTITUTION

## 1. Dual-Loop Architecture (Cluster 2 ONLY)
- **Offline Agent (Fast Loop — nightly / idle CPU window):**
  - Runs strictly three scoped personas to mitigate Context Rot:
    - `optimizer_persona`: mutates optimizer class, learning rate schedule, EWC lambda, regularization. Tool: `run_sandboxed_train_eval`.
    - `architecture_persona`: mutates micro-model widths, activation/gating blocks (within `<= 5.0 MB` and `<= 35 ms` P99 budget). Tool: `run_sandboxed_train_eval`.
    - `diagnostic_persona`: runs read-only SQLite cohort diagnostics + held-out persona cohort error analysis (NEVER evaluates with same-model LLM circular simulators). Tool: `run_readonly_sql_stats`.
  - Reads/writes append-only, SHA-256 hash-chained `experiment_journal.jsonl` (never rewrites or deletes prior failed rounds) and updates `skill_library.json` (`{name, scope, content, evidence_ids}`) every `N = 5` rounds.
- **Online Agent (Slow Loop — daily strategist):**
  - Manages 5-phase state machine: `PROPOSED -> VALIDATED -> TRAINING -> LIVE_CANARY -> COMPLETED`.
  - Promotes top Offline winner into deterministic user-bucketed canary ramp (`5% -> 20% -> 50% -> 100%`) monitored continuously via Mixture Sequential Probability Ratio Test (`mSPRT`) always-valid p-values (`alpha = 0.01`) on both primary `V_S2` and guardrails (P99 latency, error rate, `R_doom`, `p_nov`).
  - Instant `< 1 ms` atomic swap rollback to `last_known_good.fbm` on ANY guardrail breach.

## 2. Fail-Closed Security & Anti-Reward-Hacking Invariants
- **Cryptographic Immutability:** On every evolution cycle and model load, verify Ed25519 signature of `constitution/constitution.json` and `constitution/eval_sealed.py` against `constitution/trust_anchor.json`. If verification fails, lock evolution permanently and run in safe static serving mode.
- **Anti-2026-Failure-Mode Verifier (Fail-Closed):**
  - **No Batch/Negative Shrinking (RecEvolve defense):** Training batch size and negative-sample pool size are read-only constants injected by the verifier; candidate mutations cannot alter them.
  - **No Temporal or Target Leakage (RankEvolve/EvoPilot defense):** Strictly enforce `max(T_train) < min(T_val) < min(T_sealed_test)` and reject any feature referencing future columns or target labels via static AST inspection + permutation leakage canary.
  - **No Silent Model Bloat (Search Co-Scientist defense):** Enforce artifact size `<= 5.0 MB` and live Redmi 9i replay P99 `<= 35.0 ms`.
  - **No Single-Seed Luck (A-MLE defense):** Candidate MUST beat incumbent across 3 independent random seeds on the quarantined sealed test set.
  - **No Low-Overlap IPS Mirages:** Reject any candidate with `ESS < 0.35 * N_eval`.
  - **No Indirect Prompt Injection:** NEVER pass raw post bodies, usernames, or comments into any evolution agent prompt—strictly typed numeric aggregates and anonymized bucket stats only.
- **CodeAct Execution Sandbox:** Execute every candidate mutation in a subprocess confined with Linux Landlock (read-only code, write-only ephemeral `/tmp/fb_trial`), `seccomp-bpf` (no sockets/`execve`/`ptrace`), `RLIMIT_AS = 512 MB`, `RLIMIT_CPU = 600 s`, and Cluster 2 CPU affinity (`0-3`).
