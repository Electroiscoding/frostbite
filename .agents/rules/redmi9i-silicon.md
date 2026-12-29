---
trigger: glob
globs: "*.rs, *.cpp, *.c, *.h, *.toml, *.sh, ops/**"
description: Hardware-physics constraints for Redmi 9i (MediaTek Helio G25 / ARMv8.0-A Cortex-A53), NEON optimization, cluster pinning, SQLite WAL hardening, eMMC flash endurance, and Android/MIUI 24/7 survival.
---

# REDMI 9i HARDWARE PHYSICS & OS SURVIVAL SPECIFICATION

## 1. ARMv8.0-A Cortex-A53 Compilation & SIMD Rules
- Target triple: `aarch64-linux-android` / `armv8l` Termux native C++17 (`clang++`/`g++`), or `aarch64-unknown-linux-musl` static build.
- Compiler flags:
  - 64-bit `aarch64`: `-C target-cpu=cortex-a53` (Rust) or `-mcpu=cortex-a53 -O3` (Clang/GCC).
  - 32-bit `armv8l` Termux userland (observed on live Redmi 9i): `-march=armv8-a -mfpu=neon-vfpv4 -O3` (Clang/GCC).
- **STRICTLY FORBIDDEN:** `+dotprod`, `+fp16`, `+i8mm`, `arm8.2-a` (Cortex-A53 is ARMv8.0-A; unsupported opcodes crash with `SIGILL`).
- **Cache-Line Alignment:** All 64-dim INT8 embeddings (`int8_t[64]` / `[i8; 64]`) MUST be `alignas(64)` / `#[repr(align(64))]` so every vector occupies exactly 1 Cortex-A53 L1d cache line (64 bytes).
- **In-Order Pipeline Discipline:** Unroll inner dot-product loops 4x, interleave `__builtin_prefetch` / `prfm PLDL1KEEP` hints into free dual-issue slots, and use `vmlal_s8` (`SMULL`/`SMLAL` + `SADALP`) for INT8 or `veorq_u8` + `vcntq_u8` (`EOR+CNT`) for 64-bit binary coarse filtering.
- **CPU Affinity Pinning (`sched_setaffinity`):**
  - `frostbite-serve` worker pool (4 threads): pin strictly to CPUs `4,5,6,7` (Cluster 1 @ 2.0 GHz).
  - Async ring-buffer flusher, HNSW inserter, nightly trainer, and CodeAct sandbox: pin strictly to CPUs `0,1,2,3` (Cluster 2 @ 1.5 GHz) with `nice -n 15` and `ionice -c 3`.

## 2. Memory & Swap Discipline (4 GB LPDDR4X)
- Hard steady-state serving RSS target `<= 214 MB` (ceiling `240 MB`); nightly peak `<= 534 MB` (ceiling `560 MB`).
- Pre-allocate thread-local scratch arenas for candidate scoring and FaX-DPP Cholesky buffers (ZERO per-request heap allocations on hot path).
- `mmap` read-only model weight files (`MAP_SHARED`) and advise `MADV_WILLNEED` on L1d-resident User Tower (19.7 KB) and LTR MLP (4.1 KB).
- Monitor `/proc/self/status` `VmRSS` and `/proc/meminfo` `MemAvailable`; if `MemAvailable < 450 MB`, shed cache LRU size by 50% and defer nightly training immediately to stay clear of Android `lmkd`.

## 3. SQLite WAL Hardening & eMMC 5.1 Flash Endurance
- Store SQLite DB strictly on internal eMMC (`/data/data/com.termux/files/home/frostbite/data/`), NEVER on microSD or `/sdcard`.
- Mandatory initialization PRAGMA sequence with read-back assertion on every connection:
  - `PRAGMA page_size = 4096;`
  - `PRAGMA journal_mode = WAL;` (assert read-back `== wal`)
  - `PRAGMA synchronous = NORMAL;` (assert read-back `== 1`; use `FULL` ONLY on `constitution_audit.db`)
  - `PRAGMA wal_autocheckpoint = 256;` (~1 MB cap)
  - `PRAGMA journal_size_limit = -1;`
  - `PRAGMA busy_timeout = 5000;`
  - `PRAGMA mmap_size = 33554432;` (32 MB cap)
  - `PRAGMA cache_size = -8000;` (8 MB per read connection)
  - `PRAGMA foreign_keys = ON;`
- **Single-Writer Pool = 1:** Exactly one dedicated writer thread drains the lock-free MPSC telemetry ring buffer every 5 seconds or 512 events in a single `BEGIN IMMEDIATE ... COMMIT` transaction.
- **Checkpoint Starvation Prevention:** Bound every read transaction `< 100 ms`; run `PRAGMA wal_checkpoint(PASSIVE)` every 60 s and `TRUNCATE` only during 03:00 AM maintenance window.
- **ENOSPC Disk-Full Floor:** Check `statvfs` before every write batch; if `free_bytes < 67_108_864` (64 MiB), reject non-critical telemetry with HTTP 507, pause training, and run emergency retention GC.

## 4. Android / MIUI 24/7 Server Survival & Thermals
- Provide `ops/redmi9i/setup_survival.sh` automating: `termux-wake-lock`, MIUI battery optimization exemption + Recents padlock checklist, and ADB `device_config put activity_manager max_phantom_processes 2147483647`.
- **Thermal/Battery Watchdog (`ops/redmi9i/thermal_guard.sh`):** Poll `/sys/class/thermal/thermal_zone*/temp` and `/sys/class/power_supply/battery/{capacity,temp}` every 5 s:
  - At SoC `>= 52°C` or Battery `>= 42°C`: immediately pause Cluster 2 training/evolution and halve HNSW `ef_search` (`64 -> 32`).
  - At SoC `>= 62°C` or Battery `>= 46°C`: engage thermal survival mode (serve XFetch cache + lightweight popularity/recency fallback) and fire local/webhook alert.
- **Battery Swelling Guard:** Support smart-plug/root charge-cycling hooks maintaining Li-Polymer state-of-charge between 40% and 80%.
