# Forensic Audit of `cool-bohr` & Live Redmi 9i Hardware

**Audit Date:** 2026-12-29  
**Audit Mode:** 100% READ-ONLY (`cool-bohr` untouched)  
**Target Sibling Repo:** `/home/soham/Documents/antigravity/cool-bohr`

---

## 1. Repository & Process Map (`cool-bohr`)

`cool-bohr` contains 5 subdirectories; only `phone-whisper-server` is the active Redmi 9i phone-server runtime:
- `phone-whisper-server/` — Live Python HTTP gateway + AI/media/recsys server deployed to Termux on the Redmi 9i and fronted by `https://phone-whisper-server.pages.dev` (Cloudflare Quick Tunnel auto-synced by `mobile/start_ai.sh`).
- `nikolinus/`, `nikolinus-chat/`, `nikolinus-chat-android/`, `nikolinus-runner/` — Separate legacy Firebase-clone / chat / Android app projects.

### Live Running Processes Observed on Redmi 9i (`192.168.29.2:5555` via ADB)
- `python3 -u /data/data/com.termux/files/home/gateway.py` — Main HTTP gateway (`ThreadedHTTPServer` bound to `0.0.0.0:8080`, `gateway.py:16870-16872`).
- `python3 -u /data/data/com.termux/files/home/Swades/swades_daemon.py` — Swades agent daemon (`port 6081`).
- `python3 -u -m services.swades_notifier.worker` — Notifier worker.
- `python3 -u /data/data/com.termux/files/home/battery_alarm.py` — Battery monitor.
- `python3 -u /data/data/com.termux/files/home/services/video_explainer_service.py` — Video explainer microservice (`port 8095`).

---

## 2. Live Redmi 9i Hardware & Toolchain Ground Truth (No Sugarcoating)

Inspected live via `adb -s 192.168.29.2:5555 shell`:
- **Architecture & Userland:** `CPU architecture: 8`, `model name: ARMv8 Processor rev 4 (v8l)` — Termux on this Redmi 9i runs a **32-bit `armv8l` userland**!
- **CPU ISA Features (`/proc/cpuinfo`):** `half thumb fastmult vfp edsp neon vfpv3 tls vfpv4 idiva idivt lpae evtstrm aes pmull sha1 sha2 crc32`.
  - **Confirmed Absent:** `asimddp` (`SDOT`/`UDOT`) and `fphp` (FP16 SIMD) are **100% absent**, matching our ARMv8.0-A silicon model.
- **Installed Compilers & Tools:**
  - **Phone (Termux):** `/data/data/com.termux/files/usr/bin/clang`, `clang++`, `gcc`, `g++`, `python3`, `ffmpeg`, `ffprobe`. **`rustc` and `cargo` are NOT installed on the phone.**
  - **Local PC:** `/usr/bin/gcc`, `/usr/bin/g++`, `/home/soham/Android/Sdk/platform-tools/sqlite3`, `/home/soham/.global_venv/bin/python3` (`torch 2.12.1+cu130`, `numpy 2.4.6`, `cryptography`). **`rustc` and `cargo` are NOT installed locally.**
  - **Engineering Decision (Honest):** Because `AGENTS.md` permits **Rust or C++17 with ARMv8.0 NEON** for `frostbite-serve`, implementing `frostbite-serve` in **C++17 (`g++`/`clang++` with `-O3 -march=armv8-a -mfpu=neon-vfpv4` on `armv8l` / `-mcpu=cortex-a53` on `aarch64`)** compiles natively on BOTH the PC and the Redmi 9i without external toolchain downloads or cross-compile friction.
- **Live Memory Snapshot (`free -m`):** `3790 MB` total RAM, `2333 MB` available, `2047 MB` swap (`514 MB` used).

---

## 3. Database, IDs, and Existing Feed-Sorting Seam in `cool-bohr`

### Existing Persistence & Model State
- `gateway.py` uses Python's built-in `sqlite3` (`gateway.py:27, 612-885, 1169-2045`) for gateway state/media/jobs.
- Current recommender lives in `phone-whisper-server/recsys/engine.py` (`731` lines) + `frostbite_nextgen.pt` / `frostbite_nextgen_np.npz` (`6,000` synthetic/indexed items, `128-d` NumPy embeddings, `15-d` category affinity `aff`, `hist_ids` supporting both `str` and `int` IDs, `posts` optional inline candidate list).

### Exact Feed-Sorting Seam (`gateway.py`)
- **GET Info:** `gateway.py:8397` -> `handle_feed_recommend_get` (`gateway.py:14680-14699`)
- **GET Status:** `gateway.py:8392` -> `handle_feed_recommend_status` (`gateway.py:14793-14811`)
- **POST Rank Entry Point:** `gateway.py:8832` (`elif path in ["/v1/recommend", "/recommend", "/v1/rank", "/rank", "/v1/feed/rank"]:`) -> `handle_feed_recommend(self)` (`gateway.py:14717-14791`).
  - Parses JSON body (`aff`, `user` / `userContext` tastes+roadmap, `hist_ids`/`history`, `demo`, `seen`, `today`, `n`/`count`/`items`/`topK`, `fresh`, `div`, `eps`, `posts`).
  - Calls `engine = self._get_recsys_engine()` (`gateway.py:14701-14715`) -> `engine.recommend(...)` (`recsys/engine.py:613`).
- **Existing Proxy Pattern:** `gateway.py:8238-8244` & `services/swades_proxy.py` already demonstrate clean loopback HTTP/UDS proxying with `http.client` and CORS headers.

---

## 4. Minimal `< 120`-Line Hexagonal UDS Adapter Design (Future Milestone 4)

To keep `cool-bohr` 100% safe and reversible:
1. Create ONE isolated module `phone-whisper-server/adapters/frostbite/client.py` (`< 100` lines):
   - Connects via `socket.AF_UNIX` (`SOCK_STREAM`) to `/data/data/com.termux/files/usr/tmp/frostbite.sock` (or loopback `127.0.0.1:18443` fallback with `X-Frostbite-HMAC`).
   - Enforces `25 ms` soft / `40 ms` hard socket timeout.
   - Implements `CLOSED -> OPEN -> HALF_OPEN` Circuit Breaker (trips on 5 consecutive errors/timeouts or `>15%` error rate over 20 requests; 10 s cooldown; 3 consecutive successes to close).
   - Provides non-blocking bounded async ring/queue outbox (`POST /v1/events/batch`) with drop-oldest cap so `cool-bohr` never blocks or OOMs if Frostbite is offline.
2. Feature-flagged hook (`FROSTBITE_UDS_ENABLED=1`) inside `handle_feed_recommend` (`gateway.py:14775`):
   - When enabled and breaker is `CLOSED`/`HALF_OPEN`, tries `frostbite_client.rank(...)`; on any timeout/error/disabled state, falls through **losslessly** to `self._get_recsys_engine().recommend(...)` with `0` user-visible errors.
3. **Zero edits to `cool-bohr` will be made until the human reviews and approves the Phase 2/Milestone 4 Implementation Plan.**
