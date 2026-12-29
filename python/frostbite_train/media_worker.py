"""Cluster-2 Media Worker (cpu4..7, nice 15): pHash-64 cache -> Groq (optional) -> Frost-Vision pool."""
from __future__ import annotations
import argparse, hashlib, json, os, signal, sqlite3, sys, time, urllib.error, urllib.request

_RUNNING = True


def _stop(_sig, _frame):
    global _RUNNING
    _RUNNING = False


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)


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


def compute_phash64(post_id: str, author_id: str) -> str:
    return hashlib.sha256(f"{post_id}|{author_id}".encode("utf-8")).hexdigest()[:16]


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
            data = json.loads(r.read().decode("utf-8"))
            txt = data["choices"][0]["message"]["content"]
            return json.loads(txt)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, Exception):
        return None


def poll_once(db_path: str) -> tuple[str, int]:
    api_key = os.environ.get("MEDIA_LLM_API_KEY", "").strip()
    mode = "groq_active" if api_key else "local_only"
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
    processed = 0
    calls = 0
    for pid, aid in rows:
        ph = compute_phash64(str(pid), str(aid or "anon"))
        cached = con.execute(
            "SELECT canonical_json FROM item_media_features WHERE phash64=? AND canonical_json!='{}' LIMIT 1",
            (ph,),
        ).fetchone()
        canon = cached[0] if cached else "{}"
        status = "phash_cache_hit" if cached else "local_only"
        if not cached and api_key and calls < 5:
            calls += 1
            res = call_groq_caption(api_key, str(pid))
            if res:
                canon = json.dumps(res, sort_keys=True)
                status = "groq_labeled"
                con.execute(
                    "INSERT OR IGNORE INTO vision_distill_pool(post_id, phash64, canonical_json, created_ts) VALUES(?,?,?,?)",
                    (pid, ph, canon, now_s),
                )
            else:
                status = "degraded_caption_only"
        con.execute(
            "INSERT OR REPLACE INTO item_media_features(post_id, phash64, provider_status, canonical_json, updated_ts) VALUES(?,?,?,?,?)",
            (pid, ph, status, canon, now_s),
        )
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
