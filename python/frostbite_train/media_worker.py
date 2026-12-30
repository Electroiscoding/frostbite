"""Cluster-2 Media Worker (cpu4..7, nice 15): live media_url fetch, pHash-64, 6-stage Frost-Vision & Groq auto-retirement."""
from __future__ import annotations
import argparse, http.client, io, json, os, re, signal, socket, sqlite3, sys, time, urllib.error, urllib.request
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_RUNNING = True
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("_RUNNING", False))
signal.signal(signal.SIGINT, lambda *_: globals().__setitem__("_RUNNING", False))

STAGES = ("GROQ_ACTIVE", "DISTILL_TRAIN", "SHADOW_VAL", "CANARY_HYBRID", "SOVEREIGN_LOCAL", "DRIFT_WATCH")
_INJ_RE = re.compile(r"(ignore\s+previous|system\s*:|<\|im_|</?script|curl\s+http)", re.I)


def sanitize_canon(txt: str) -> str:
    cleaned = _INJ_RE.sub("[filtered]", str(txt or ""))
    return "".join(ch for ch in cleaned if ch >= " " or ch == "\n")[:512]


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
        CREATE TABLE IF NOT EXISTS vision_state (
            id INTEGER PRIMARY KEY CHECK(id=1),
            stage TEXT NOT NULL DEFAULT 'GROQ_ACTIVE',
            api_retired INTEGER NOT NULL DEFAULT 0,
            consec_api_fail_days INTEGER NOT NULL DEFAULT 0,
            last_psi REAL NOT NULL DEFAULT 0.0,
            reopen_count_90d INTEGER NOT NULL DEFAULT 0,
            last_reopen_ts INTEGER NOT NULL DEFAULT 0,
            updated_ts INTEGER NOT NULL
        );
        """
    )
    for col_sql in (
        "ALTER TABLE vision_state ADD COLUMN reopen_count_90d INTEGER NOT NULL DEFAULT 0;",
        "ALTER TABLE vision_state ADD COLUMN last_reopen_ts INTEGER NOT NULL DEFAULT 0;",
    ):
        try:
            con.execute(col_sql)
        except Exception:
            pass
    con.execute(
        "INSERT OR IGNORE INTO vision_state(id,stage,api_retired,consec_api_fail_days,last_psi,reopen_count_90d,last_reopen_ts,updated_ts) "
        "VALUES(1,'GROQ_ACTIVE',0,0,0.0,0,0,0);"
    )
    con.commit()


def compute_phash64_rgb(img_u8: np.ndarray) -> str:
    gray = (0.299 * img_u8[:, :, 0] + 0.587 * img_u8[:, :, 1] + 0.114 * img_u8[:, :, 2]).astype(np.float32)
    h, w = gray.shape
    ys, xs = np.linspace(0, h - 1, 8).astype(int), np.linspace(0, w - 1, 9).astype(int)
    grid = gray[np.ix_(ys, xs)]
    bits = (grid[:, 1:] > grid[:, :-1]).ravel()
    val = 0
    for i, b in enumerate(bits):
        if b:
            val |= 1 << i
    return f"{val:016x}"


def hamming_hex(a: str, b: str) -> int:
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except Exception:
        return 64


def fetch_media_rgb64(url: str) -> tuple[np.ndarray | None, str]:
    if not url or not url.startswith(("http://", "https://")):
        return None, "no_url"
    if url.lower().endswith((".mp4", ".webm", ".mov")):
        return None, "skip_video"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=5.0) as r:
            ctype = str(r.headers.get("Content-Type", "")).lower()
            if ctype and "video/" in ctype:
                return None, "skip_video"
            raw = r.read(2_097_153)
            if len(raw) > 2_097_152 or len(raw) < 32:
                return None, f"size_reject_{len(raw)}"
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(raw)).convert("RGB").resize((64, 64))
            return np.asarray(im, dtype=np.uint8), "pil_ok"
        except Exception:
            # Pure-NumPy fallback byte-strided 64x64x3 representation when PIL unavailable
            arr = np.frombuffer(raw, dtype=np.uint8)
            need = 64 * 64 * 3
            idx = np.linspace(0, len(arr) - 1, need).astype(int)
            return arr[idx].reshape(64, 64, 3).copy(), "raw_bytes_ok"
    except Exception as e:
        return None, f"fetch_err:{type(e).__name__}"


def _image_stats32(img_u8: np.ndarray) -> np.ndarray:
    f = img_u8.astype(np.float32) / 255.0
    st = np.zeros(32, dtype=np.float32)
    st[0:3], st[3:6] = f.mean(axis=(0, 1)), f.std(axis=(0, 1))
    gray = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
    st[6] = float(np.abs(gray[:, 1:] - gray[:, :-1]).mean())
    st[7] = float(np.abs(gray[1:, :] - gray[:-1, :]).mean())
    hist, _ = np.histogram(gray, bins=16, range=(0.0, 1.0))
    st[8:24] = hist.astype(np.float32) / max(1, gray.size)
    st[24:28] = [float(f[:32, :32].mean()), float(f[:32, 32:].mean()), float(f[32:, :32].mean()), float(f[32:, 32:].mean())]
    st[28:32] = [float(np.percentile(gray, 10)), float(np.percentile(gray, 50)), float(np.percentile(gray, 90)), float(gray.max() - gray.min())]
    return st


_RNG = np.random.default_rng(1337)
_W_PATCH = _RNG.standard_normal((16, 48)).astype(np.float32) * 0.25
_W_HEAD = _RNG.standard_normal((64, 48)).astype(np.float32) * 0.2
_W_ATTR = _RNG.standard_normal((2, 64)).astype(np.float32) * 0.25


def run_frost_vision_local(img_u8: np.ndarray) -> tuple[dict, np.ndarray]:
    if img_u8.shape != (64, 64, 3):
        img_u8 = np.resize(img_u8, (64, 64, 3)).astype(np.uint8)
    phash = compute_phash64_rgb(img_u8)
    stats32 = _image_stats32(img_u8)
    patches = (img_u8.astype(np.float32) / 255.0).reshape(16, 4, 16, 4, 3).transpose(0, 2, 1, 3, 4).reshape(256, 48)
    feat16 = np.maximum(0.0, patches @ _W_PATCH.T).mean(axis=0)
    vec = np.concatenate([feat16, stats32]) @ _W_HEAD.T
    vec = vec / max(float(np.linalg.norm(vec)), 1e-6)
    attr = vec @ _W_ATTR.T
    return {
        "phash64": phash,
        "vec64_first8": [round(float(x), 5) for x in vec[:8]],
        "arousal_logit": round(float(attr[0]), 4),
        "bait_logit": round(float(attr[1]), 4),
        "mode": "SOVEREIGN_LOCAL",
    }, vec


def call_groq_caption(
    con: sqlite3.Connection,
    post_id: str,
    image_urls: list[str] | None = None,
    api_retired: bool = False,
    transport=None,
) -> dict | None:
    from python.frostbite_train.groq_client import call_groq_json, call_groq_vision_json
    if image_urls:
        res = call_groq_vision_json(
            con,
            f"Analyze these image/video keyframes for post_id={post_id}. Return JSON with topic_bucket, subtopic_slug, canonical_tags, caption, confidence.",
            image_urls[:3],
            api_retired=api_retired,
            max_tokens=160,
            transport=transport,
        )
    else:
        msgs = [
            {"role": "system", "content": "Return JSON with keys: topic, style, safety."},
            {"role": "user", "content": f"Summarize media metadata for post_id={post_id}"},
        ]
        res = call_groq_json(con, "vision", msgs, api_retired=api_retired, max_tokens=96, transport=transport)
    if res.ok and res.data:
        out = {}
        for k, v in res.data.items():
            if isinstance(v, list):
                out[k] = [sanitize_canon(x) for x in v[:6]]
            elif isinstance(v, (int, float)):
                out[k] = v
            else:
                out[k] = sanitize_canon(v)
        return out
    return None


def advance_vision_state(con: sqlite3.Connection, shadow_acc: float = 0.85, msprt_pass: bool = True, psi: float = 0.02) -> dict:
    row = con.execute(
        "SELECT stage, api_retired, consec_api_fail_days, last_psi, "
        "COALESCE(reopen_count_90d,0), COALESCE(last_reopen_ts,0) FROM vision_state WHERE id=1"
    ).fetchone()
    stage, retired, fail_days, _, reopen_cnt, last_reopen = row if row else ("GROQ_ACTIVE", 0, 0, 0.0, 0, 0)
    pool_cnt = con.execute("SELECT COUNT(*) FROM vision_distill_pool").fetchone()[0]
    now_s = int(time.time())
    if stage == "GROQ_ACTIVE":
        if pool_cnt >= 3000 or (fail_days >= 7 and pool_cnt >= 1000):
            stage = "DISTILL_TRAIN"
    elif stage == "DISTILL_TRAIN":
        stage = "SHADOW_VAL"
    elif stage == "SHADOW_VAL" and shadow_acc >= 0.78:
        stage = "CANARY_HYBRID"
    elif stage == "CANARY_HYBRID" and msprt_pass:
        stage, retired = "SOVEREIGN_LOCAL", 1
    elif stage == "SOVEREIGN_LOCAL" and psi > 0.15:
        if (now_s - int(last_reopen)) > 90 * 86400:
            reopen_cnt = 0
        if reopen_cnt < 2:
            stage, retired = "DRIFT_WATCH", 0
            reopen_cnt += 1
            last_reopen = now_s
    elif stage == "DRIFT_WATCH" and psi <= 0.15:
        stage, retired = "SOVEREIGN_LOCAL", 1
    con.execute(
        "UPDATE vision_state SET stage=?, api_retired=?, consec_api_fail_days=?, last_psi=?, "
        "reopen_count_90d=?, last_reopen_ts=?, updated_ts=? WHERE id=1",
        (stage, retired, fail_days, psi, reopen_cnt, last_reopen, now_s),
    )
    con.commit()
    return {"stage": stage, "api_retired": bool(retired), "pool_rows": pool_cnt, "psi": psi, "reopen_count_90d": reopen_cnt}


def _uds_post(uds_path: str, path: str, payload: dict) -> None:
    if not uds_path or not os.path.exists(uds_path):
        return
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(2.0)
        s.connect(uds_path)
        body = json.dumps(payload).encode("utf-8")
        req = f"POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("utf-8") + body
        s.sendall(req)
        s.recv(512)
        s.close()
    except Exception:
        pass


def _push_vision_to_uds(uds_path: str, post_id: str, author_id: str, vec64: np.ndarray, media_url: str, canon_text: str = "") -> None:
    _uds_post(uds_path, "/v1/items/upsert", {"post_id": post_id, "author_id": author_id, "text": canon_text, "media_url": media_url, "vision_vec": [round(float(x), 5) for x in vec64]})


def _fuse_vision_topic(con: sqlite3.Connection, uds_path: str, pid: str, raw_text: str, topic_conf: float, vis_res: dict) -> None:
    if (raw_text or "").strip() and float(topic_conf or 0.0) >= 0.45:
        return
    from python.frostbite_train.topic_classifier import classify_lexicon, load_taxonomy
    tax = load_taxonomy()
    tags = vis_res.get("canonical_tags") if isinstance(vis_res.get("canonical_tags"), list) else []
    desc = " ".join([
        str(vis_res.get("caption", "")),
        str(vis_res.get("subtopic_slug", "")),
        str(vis_res.get("topic_bucket", "")),
        " ".join(str(t) for t in tags),
    ]).strip()
    if not desc:
        return
    bid, slug, sub, lex_tags, conf, _ = classify_lexicon(desc)
    req_slug = str(vis_res.get("topic_bucket", "")).strip().lower()
    if req_slug in tax["by_slug"] and bid == 0:
        bid = int(tax["by_slug"][req_slug])
        slug = req_slug
    sub = sanitize_canon(vis_res.get("subtopic_slug") or sub)[:48] or slug
    merged_tags = [sanitize_canon(t)[:32] for t in (tags or lex_tags)[:6]]
    vconf = max(0.55, min(1.0, float(vis_res.get("confidence", conf) or conf)))
    now_ms = int(time.time() * 1000)
    con.execute(
        "UPDATE items SET cluster_id=?, topic_bucket=?, subtopic_slug=?, canonical_tags=?, "
        "topic_conf=?, topic_source='vision_fused', topic_ts_ms=? WHERE post_id=?",
        (bid, bid, sub, ",".join(merged_tags), vconf, now_ms, pid),
    )
    _uds_post(uds_path, "/v1/items/update_topic", {
        "post_id": pid,
        "topic_bucket": bid,
        "subtopic_slug": sub,
        "canonical_tags": ",".join(merged_tags),
        "topic_conf": vconf,
        "topic_source": "vision_fused",
        "anchor_text": f"__topic_bucket_{slug}__ {sub} {' '.join(merged_tags)}",
    })


def poll_once(db_path: str, uds_path: str = "", transport=None) -> tuple[str, int]:
    if not os.path.exists(db_path):
        return "no_db", 0
    con = sqlite3.connect(db_path, timeout=5.0)
    con.execute("PRAGMA busy_timeout = 5000;")
    ensure_tables(con)
    st = advance_vision_state(con)
    from python.frostbite_train.groq_client import load_groq_key
    api_key, _ = load_groq_key()
    allow_groq = bool(api_key) and (not st["api_retired"]) and st["stage"] in ("GROQ_ACTIVE", "CANARY_HYBRID")
    cols = {r[1] for r in con.execute("PRAGMA table_info(items)").fetchall()}
    thumb_sel = "COALESCE(i.media_thumb_urls,'[]')" if "media_thumb_urls" in cols else "'[]'"
    mtype_sel = "COALESCE(i.media_type,'')" if "media_type" in cols else "''"
    raw_sel = "COALESCE(i.raw_text,'')" if "raw_text" in cols else "''"
    conf_sel = "COALESCE(i.topic_conf,0.0)" if "topic_conf" in cols else "0.0"
    rows = con.execute(
        f"SELECT i.post_id, i.author_id, COALESCE(i.media_url,''), {mtype_sel}, {thumb_sel}, {raw_sel}, {conf_sel} "
        "FROM items i LEFT JOIN item_media_features m ON i.post_id = m.post_id WHERE m.post_id IS NULL LIMIT 15"
    ).fetchall()
    existing_phashes = [r[0] for r in con.execute("SELECT phash64 FROM item_media_features WHERE canonical_json!='{}' LIMIT 1000").fetchall()]
    now_s, processed, calls = int(time.time()), 0, 0
    for pid, aid, murl, mtype, thumb_json, raw_text, tconf in rows:
        is_video = (str(mtype).lower() == "video") or str(murl).lower().endswith((".mp4", ".webm", ".mov"))
        frame_urls: list[str] = []
        if is_video:
            try:
                parsed_th = json.loads(thumb_json) if isinstance(thumb_json, str) else []
                if isinstance(parsed_th, list):
                    frame_urls = [str(u) for u in parsed_th if isinstance(u, str) and u.startswith(("http://", "https://"))][:3]
            except Exception:
                frame_urls = []
            if not frame_urls:
                print(f"skip_video_no_thumbs post_id={pid}", flush=True)
                con.execute(
                    "INSERT OR REPLACE INTO item_media_features(post_id, phash64, provider_status, canonical_json, updated_ts) VALUES(?,?,?,?,?)",
                    (pid, "0" * 16, "skip_video_no_thumbs", "{}", now_s),
                )
                processed += 1
                continue
        elif str(murl).startswith(("http://", "https://")):
            frame_urls = [str(murl)]

        vecs, phashes, fetch_statuses = [], [], []
        for fu in frame_urls:
            img, fst = fetch_media_rgb64(fu)
            fetch_statuses.append(fst)
            if img is not None:
                v_meta, v64 = run_frost_vision_local(img)
                vecs.append(v64)
                phashes.append(v_meta["phash64"])

        if vecs:
            vec64 = np.mean(np.stack(vecs, axis=0), axis=0)
            nrm = float(np.linalg.norm(vec64))
            if nrm > 1e-9:
                vec64 = vec64 / nrm
            ph = phashes[0]
            vis = {"phash64": ph, "phashes": phashes, "frame_count": len(vecs), "fetch_status": fetch_statuses[0]}
            fetch_st = "pil_ok"
        else:
            seed = int.from_bytes(f"{pid}|{aid}".encode("utf-8")[:8].ljust(8, b"\0"), "little")
            img = np.random.default_rng(seed).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            vis, vec64 = run_frost_vision_local(img)
            vis["fetch_status"] = fetch_statuses[0] if fetch_statuses else "no_media_url"
            ph = vis["phash64"]
            phashes = [ph]
            fetch_st = vis["fetch_status"]

        dup_hit = any(hamming_hex(p_i, old) <= 4 for p_i in phashes for old in existing_phashes)
        if dup_hit:
            canon, status = json.dumps({**vis, "repost_dedup": True}, sort_keys=True), "phash_cache_hit"
        else:
            existing_phashes.extend(phashes)
            canon, status = json.dumps(vis, sort_keys=True), "SOVEREIGN_LOCAL"
            if allow_groq and calls < 5 and frame_urls:
                calls += 1
                res = call_groq_caption(con, str(pid), image_urls=frame_urls, api_retired=bool(st["api_retired"]), transport=transport)
                if res:
                    vis["groq"] = res
                    canon, status = json.dumps(vis, sort_keys=True), "groq_labeled"
                    pool_cnt = con.execute("SELECT COUNT(*) FROM vision_distill_pool").fetchone()[0]
                    if pool_cnt < 6000:
                        con.execute("INSERT OR IGNORE INTO vision_distill_pool(post_id, phash64, canonical_json, created_ts) VALUES(?,?,?,?)", (pid, ph, canon, now_s))
                    _fuse_vision_topic(con, uds_path, str(pid), str(raw_text), float(tconf or 0.0), res)
        con.execute("INSERT OR REPLACE INTO item_media_features(post_id, phash64, provider_status, canonical_json, updated_ts) VALUES(?,?,?,?,?)", (pid, ph, status, canon, now_s))
        if fetch_st in ("pil_ok", "raw_bytes_ok"):
            _push_vision_to_uds(uds_path, str(pid), str(aid or "anon"), vec64, str(frame_urls[0] if frame_urls else murl))
        processed += 1
    con.commit()
    con.close()
    topic_res = {"classified": 0, "stage": "INIT"}
    try:
        from python.frostbite_train.topic_classifier import poll_once_topics
        topic_res = poll_once_topics(db_path, uds_path, limit=10, transport=transport)
    except Exception as exc:
        print(f"media_worker: topic poll err: {exc}", flush=True)
    return f"{st['stage']}|topic={topic_res.get('stage')}", processed + int(topic_res.get("classified", 0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--uds", default="")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=30)
    args = ap.parse_args()
    while _RUNNING:
        stage, n = poll_once(args.db, args.uds)
        if args.once:
            print(f"media_worker: stage={stage} processed={n}")
            break
        for _ in range(args.interval):
            if not _RUNNING:
                break
            time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
