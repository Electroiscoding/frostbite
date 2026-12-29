# 02. Redmi 9i Silicon, NEON, SQLite WAL & OS Survival

## CPU & ISA Constraints
- SoC: MediaTek Helio G25 (`MT6762G`), 4× Cortex-A53 @ 2.0 GHz (Cluster 1: CPUs 4–7) + 4× Cortex-A53 @ 1.5 GHz (Cluster 2: CPUs 0–3).
- **ARMv8.0-A ONLY:** No `asimddp` (`sdot`/`udot`), no FP16 SIMD (`fmlal`), no NPU.
- Build flags: `-O3 -march=armv8-a -mfpu=neon-vfpv4` (32-bit `armv8l` Termux) or `-O3 -mcpu=cortex-a53` (`aarch64`). Disassembly gate via `objdump -d` MUST fail on `sdot|udot|fmlal`.
- All 64-dim INT8 embeddings MUST be `alignas(64)` (64 bytes = 1 L1d cache line). Unroll inner dot loops 4× with prefetch hints.

## Memory & Cluster Pinning
- Cluster 1 (`sched_setaffinity` CPUs 4–7): `frostbite-serve` 4 worker threads, steady RSS `<= 240 MB`, zero per-request heap allocations (thread-local scratch arenas).
- Cluster 2 (`taskset -c 0-3 nice -n 15 ionice -c 3`): ring-buffer SQLite writer, HNSW compaction, nightly training (`<= 560 MB` peak), Groq media adapter, CodeAct sandbox.
- `MemAvailable < 450 MB`: shrink LRU caches by 50% and defer nightly training.

## SQLite WAL & Flash Protection
- Mandatory PRAGMAs with read-back check: `page_size=4096`, `journal_mode=WAL`, `synchronous=NORMAL` (`FULL` on `constitution_audit.db`), `wal_autocheckpoint=256`, `journal_size_limit=-1`, `busy_timeout=5000`, `mmap_size=33554432`, `cache_size=-8000`, `foreign_keys=ON`.
- Single writer thread drains 16 MB lock-free MPSC ring buffer every 5 s or 512 events in one `BEGIN IMMEDIATE ... COMMIT` batch; sheds `impression` events first on overflow while preserving `save`/`reply`/`hide`/`report`.
- Check `statvfs` before every write batch: if `free_bytes < 67_108_864` (64 MiB), return HTTP 507 and run emergency retention GC.

## Thermal & Battery Watchdog
- SoC `>= 52°C` or Battery `>= 42°C`: pause Cluster 2 training/evolution and halve HNSW `ef_search` (`64 -> 32`).
- SoC `>= 62°C` or Battery `>= 46°C`: serve XFetch cache + popularity/recency fallback.
