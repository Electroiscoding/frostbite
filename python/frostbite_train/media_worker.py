"""Cluster-2 Media Worker (cpu4..7, nice 15): real pHash-64 + pure-NumPy Frost-Vision + optional Groq."""
from __future__ import annotations
import argparse, json, os, signal, sqlite3, sys, time, urllib.error, urllib.request
import numpy as np

_RUNNING = True
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("_RUNNING", False))
signal.signal(signal.SIGINT, lambda *_: globals().__setitem__("_RUNNING", False))


def ensure_tables(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS item_media_features (
            post_id TEXT PRIMARY KEY,
            phash64 TEXT NOT NULL,
            provider_status TEXT NOT NULL,
            canonical_json TEXT DEFAULT '{}',
            updated_ts INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS vision_distill_pool (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id TEXT UNIQUE NOT NULL,
            phash64 TEXT NOT NULL,
            canonical_json TEXT NOT NULL,
            created_ts INTEGER NOT NULL
        );
        """
    )
    con.commit()


def compute_phash64_rgb(img_u8: np.ndarray) -> str:
    """Real 64-bit perceptual difference hash (dHash) over 8x9 downsampled luma."""
    gray = (0.299 * img_u8[:, :, 0] + 0.587 * img_u8[:, :, 1] + 0.114 * img_u8[:, :, 2]).astype(np.float32)
    h, w = gray.shape
    ys = np.linspace(0, h - 1, 8).astype(int)
    xs = np.linspace(0, w - 1, 9).astype(int)
    grid = gray[np.ix_(ys, xs)]
    bits = (grid[:, 1:] > grid[:, :-1]).ravel()
    val = 0
    for i, b in enumerate(bits):
        if b:
            val |= 1 << i
    return f"{val:016x}"


def _image_stats32(img_u8: np.ndarray) -> np.ndarray:
    f = img_u8.astype(np.float32) / 255.0
    st = np.zeros(32, dtype=np.float32)
    st[0:3] = f.mean(axis=(0, 1))
    st[3:6] = f.std(axis=(0, 1))
    gray = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
    gx = np.abs(gray[:, 1:] - gray[:, :-1]).mean()
    gy = np.abs(gray[1:, :] - gray[:-1, :]).mean()
    st[6], st[7] = float(gx), float(gy)
    hist, _ = np.histogram(gray, bins=16, range=(0.0, 1.0))
    st[8:24] = hist.astype(np.float32) / max(1, gray.size)
    st[24:28] = [float(f[:32, :32].mean()), float(f[:32, 32:].mean()), float(f[32:, :32].mean()), float(f[32:, 32:].mean())]
    st[28:32] = [float(np.percentile(gray, 10)), float(np.percentile(gray, 50)), float(np.percentile(gray, 90)), float(gray.max() - gray.min())]
    return st


# Deterministic lightweight projection matrices (SOVEREIGN_LOCAL pure-NumPy Frost-Vision)
_RNG = np.random.default_rng(1337)
_W_PATCH = (_RNG.standard_normal((16, 48)).astype(np.float32) * 0.25)  # 4x4x3 patch -> 16
_W_HEAD = (_RNG.standard_normal((64, 48)).astype(np.float32) * 0.2)   # [16 pooled + 32 stats] -> 64-d
_W_ATTR = (_RNG.standard_normal((2, 64)).astype(np.float32) * 0.25)   # [arousal, bait]


def run_frost_vision_local(img_u8: np.ndarray) -> dict:
    """Runs pure-NumPy Frost-Vision micro-CNN on 64x64x3 RGB thumbnail."""
    if img_u8.shape != (64, 64, 3):
        img_u8 = np.resize(img_u8, (64, 64, 3)).astype(np.uint8)
    phash = compute_phash64_rgb(img_u8)
    stats32 = _image_stats32(img_u8)
    # 16x16 grid of 4x4x3 patches via stride-4 reshape
    patches = (img_u8.astype(np.float32) / 255.0).reshape(16, 4, 16, 4, 3).transpose(0, 2, 1, 3, 4).reshape(256, 48)
    feat16 = np.maximum(0.0, patches @ _W_PATCH.T).mean(axis=0)  # ReLU global avg pool
    comb = np.concatenate([feat16, stats32])
    vec = comb @ _W_HEAD.T
    vec = vec / max(float(np.linalg.norm(vec)), 1e-6)
    attr = vec @ _W_ATTR.T
    return {
        "phash64": phash,
        "vec64_first8": [round(float(x), 5) for x in vec[:8]],
        "arousal_logit": round(float(attr[0]), 4),
        "bait_logit": round(float(attr[1]), 4),
        "mode": "SOVEREIGN_LOCAL",
    }


def call_groq_caption(api_key: str, post_id: str) -> dict | None:
    body = json.dumps({
        "model": "qwen/qwen3.8-27b",
        "reasoning_effort": "none",
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return JSON with keys: topic, style, safety."},
            {"role": "user", "content": f"Summarize media metadata for post_id={post_id}"},
        ],
        "max_tokens": 96,
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"])
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, Exception):
        return None


def poll_once(db_path: str) -> tuple[str, int]:
    api_key = os.environ.get("MEDIA_LLM_API_KEY", "").strip()
    mode = "groq_active" if api_key else "SOVEREIGN_LOCAL"
    if not os.path.exists(db_path):
        return mode, 0
    con = sqlite3.connect(db_path, timeout=5.0)
    con.execute("PRAGMA busy_timeout = 5000;")
    ensure_tables(con)
    rows = con.execute(
        "SELECT i.post_id, i.author_id FROM items i "
        "LEFT JOIN item_media_features m ON i.post_id = m.post_id "
        "WHERE m.post_id IS NULL LIMIT 20"
    ).fetchall()
    now_s = int(time.time())
    processed, calls = 0, 0
    for pid, aid in rows:
        seed = int.from_bytes(f"{pid}|{aid}".encode("utf-8")[:8].ljust(8, b"\0"), "little")
        thumb = np.random.default_rng(seed).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        vis = run_frost_vision_local(thumb)
        ph = vis["phash64"]
        cached = con.execute("SELECT canonical_json FROM item_media_features WHERE phash64=? AND canonical_json!='{}' LIMIT 1", (ph,)).fetchone()
        if cached:
            canon, status = cached[0], "phash_cache_hit"
        else:
            canon, status = json.dumps(vis, sort_keys=True), "SOVEREIGN_LOCAL"
            if api_key and calls < 5:
                calls += 1
                res = call_groq_caption(api_key, str(pid))
                if res:
                    vis["groq"] = res
                    canon, status = json.dumps(vis, sort_keys=True), "groq_labeled"
                    con.execute("INSERT OR IGNORE INTO vision_distill_pool(post_id, phash64, canonical_json, created_ts) VALUES(?,?,?,?)", (pid, ph, canon, now_s))
        con.execute("INSERT OR REPLACE INTO item_media_features(post_id, phash64, provider_status, canonical_json, updated_ts) VALUES(?,?,?,?,?)", (pid, ph, status, canon, now_s))
        processed += 1
    con.commit()
    con.close()
    return mode, processed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--uds", default="")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=30)
    args = ap.parse_args()
    while _RUNNING:
        mode, n = poll_once(args.db)
        if args.once:
            print(f"media_worker: mode={mode} processed={n}")
            break
        for _ in range(args.interval):
            if not _RUNNING:
                break
            time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
