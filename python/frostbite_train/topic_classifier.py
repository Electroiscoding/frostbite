"""Frost-Topic: Lexicon + Async Groq Teacher + Pure-NumPy blake2b-4096 Distillation + 6-Stage Auto-Retirement."""
from __future__ import annotations
import hashlib, http.client, json, os, re, socket, sqlite3, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from python.frostbite_train.groq_client import (
    call_groq_json, get_budget_status, load_groq_key,
    sanitize_output_field, sanitize_tags, sanitize_untrusted_text,
)

DIM = 4096
STAGES = ("GROQ_ACTIVE", "DISTILL_TRAIN", "SHADOW_VAL", "CANARY_HYBRID", "SOVEREIGN_LOCAL", "DRIFT_WATCH")
_STOPWORDS = frozenset({"the", "a", "an", "and", "or", "is", "are", "was", "to", "of", "in", "on", "for", "with", "at", "by", "this", "that", "it", "i", "you", "we", "they"})
_TAXONOMY_CACHE: dict | None = None

_DISAMBIG_PROBES = [
    ("Betelgeuse redshift measured through an 8-inch telescope in orbit", 1),
    ("JWST exoplanet spectroscopy reveals carbon in distant galaxy", 1),
    ("Mercury retrograde affecting Scorpio zodiac horoscope tonight", 2),
    ("Natal chart kundli ascendant and tarot reading for Taurus", 2),
    ("Lock-free ring buffer in C++17 with atomic memory order", 3),
    ("Debugging Python sqlite3 WAL checkpoint and git rebase", 3),
    ("Training INT8 quantized neural network transformer with PyTorch", 4),
    ("RAG agent embedding distillation benchmark on local inference", 4),
    ("ESP32 PCB voltage regulator and MOSFET circuit soldering", 5),
    ("Quantum photon optics and Bayesian theorem in thermodynamics", 6),
    ("Handloom cotton weave and natural dye apparel textiles", 7),
    ("SaaS startup founder revenue pricing and seed investor pitch", 8),
    ("Supreme Court policy law treaty and parliament election report", 9),
    ("Biryani masala spice recipe and sourdough baking in kitchen", 10),
    ("Cricket IPL wicket and marathon cardio hypertrophy workout", 11),
    ("Nolan cinema movie trailer soundtrack and anime episode meme", 12),
]


def _default_taxonomy_path() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config", "topic_taxonomy.json"))


def load_taxonomy(path: str | None = None) -> dict:
    global _TAXONOMY_CACHE
    if path is None and _TAXONOMY_CACHE is not None:
        return _TAXONOMY_CACHE
    tp = path or _default_taxonomy_path()
    with open(tp, "r", encoding="utf-8") as f:
        data = json.load(f)
    compiled = []
    by_slug = {}
    by_id = {}
    for b in data.get("buckets", []):
        bid = int(b["id"])
        slug = str(b["slug"])
        pos_pats = [re.compile(r"\b" + re.escape(c.lower()) + r"\b") for c in b.get("positive_clues", [])]
        neg_pats = [re.compile(r"\b" + re.escape(c.lower()) + r"\b") for c in b.get("negative_clues", [])]
        entry = {
            "id": bid,
            "slug": slug,
            "anchor_tokens": str(b.get("anchor_tokens", slug)),
            "pos_pats": pos_pats,
            "neg_pats": neg_pats,
            "clues": [str(c) for c in b.get("positive_clues", [])],
        }
        compiled.append(entry)
        by_slug[slug] = entry
        by_id[bid] = entry
    out = {"version": data.get("version", "1.0.0"), "buckets": compiled, "by_slug": by_slug, "by_id": by_id}
    if path is None:
        _TAXONOMY_CACHE = out
    return out


def classify_lexicon(text: str, taxonomy_path: str | None = None) -> tuple[int, str, str, list[str], float, str]:
    tax = load_taxonomy(taxonomy_path)
    low = str(text or "").lower()
    if not low.strip():
        return 0, "general_misc", "general_misc", [], 0.15, "lexicon"

    best_id, best_slug, best_score = 0, "general_misc", 0.0
    matched_tags: list[str] = []
    for b in tax["buckets"]:
        if b["id"] == 0:
            continue
        hits = []
        for pat, raw_clue in zip(b["pos_pats"], b["clues"]):
            if pat.search(low):
                weight = 1.5 if " " in raw_clue else 1.0
                hits.append((raw_clue, weight))
        neg_hits = sum(1 for pat in b["neg_pats"] if pat.search(low))
        score = sum(w for _, w in hits) - 2.0 * neg_hits
        if score > best_score:
            best_score = score
            best_id = b["id"]
            best_slug = b["slug"]
            matched_tags = sanitize_tags([h[0] for h in hits], 6)

    if best_score <= 0.0:
        return 0, "general_misc", "general_misc", [], 0.20, "lexicon"
    conf = min(0.95, 0.45 + 0.12 * best_score)
    return best_id, best_slug, best_slug, matched_tags, float(conf), "lexicon"


def _hash_idx_sign(token: str) -> tuple[int, float]:
    h = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "little")
    idx = h % DIM
    sign = 1.0 if ((h >> 12) & 1) == 0 else -1.0
    return idx, sign


def featurize_text(text: str) -> np.ndarray:
    """Deterministic blake2b-4096 signed sparse TF-IDF/L2 vector (PYTHONHASHSEED-independent)."""
    vec = np.zeros(DIM, dtype=np.float32)
    norm_txt = re.sub(r"https?://\S+", " ", str(text or "").lower())
    words = [w.strip(".,!?:;\"'()[]{}<>") for w in re.findall(r"[a-z0-9_+]+", norm_txt)]
    words = [w for w in words if w and w not in _STOPWORDS]
    if not words:
        return vec
    counts: dict[str, float] = {}
    for i, w in enumerate(words):
        counts[f"w:{w}"] = counts.get(f"w:{w}", 0.0) + 2.0
        if i + 1 < len(words):
            bg = f"bg:{w}_{words[i+1]}"
            counts[bg] = counts.get(bg, 0.0) + 1.5
        bw = f"<{w}>"
        if len(bw) >= 3:
            for n in (3, 4, 5):
                if len(bw) >= n:
                    for k in range(len(bw) - n + 1):
                        cg = f"c:{bw[k:k+n]}"
                        counts[cg] = counts.get(cg, 0.0) + 0.6
    for tok, c in counts.items():
        idx, sign = _hash_idx_sign(tok)
        vec[idx] += sign * float(np.log1p(c))
    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-8:
        vec /= nrm
    return vec


class FrostTopicModel:
    """Pure-NumPy INT8 quantized 16-class topic softmax (~64 KB weights)."""

    def __init__(self, w_i8: np.ndarray, scales: np.ndarray, b_f32: np.ndarray, meta: dict | None = None):
        self.w_i8 = w_i8.astype(np.int8)
        self.scales = scales.astype(np.float32)
        self.b_f32 = b_f32.astype(np.float32)
        self.w_f32 = self.w_i8.astype(np.float32) * self.scales[:, None]
        self.meta = meta or {}

    @classmethod
    def load(cls, model_dir: str) -> "FrostTopicModel | None":
        npz_p = os.path.join(model_dir, "frost_topic_prod.npz")
        meta_p = os.path.join(model_dir, "frost_topic_prod.meta.json")
        if not os.path.exists(npz_p):
            return None
        try:
            d = np.load(npz_p)
            meta = json.load(open(meta_p, "r", encoding="utf-8")) if os.path.exists(meta_p) else {}
            return cls(d["w_i8"], d["scales"], d["b_f32"], meta=meta)
        except Exception:
            return None

    def predict_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits = X @ self.w_f32.T + self.b_f32
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(np.clip(logits, -20.0, 20.0))
        probs = exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-9)
        cls_ids = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        return cls_ids, confs

    def predict(self, text: str) -> tuple[int, str, float]:
        x = featurize_text(text)[None, :]
        cls_ids, confs = self.predict_batch(x)
        bid = int(cls_ids[0])
        tax = load_taxonomy()
        slug = tax["by_id"].get(bid, {"slug": "general_misc"})["slug"]
        return bid, slug, float(confs[0])


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, active_classes: list[int]) -> float:
    if not active_classes:
        return 0.0
    f1s = []
    for c in active_classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def distill_frost_topic(
    db_path: str,
    out_dir: str,
    seeds: tuple[int, ...] = (7, 19, 42),
    min_f1: float = 0.72,
    min_disambig: float = 0.75,
) -> dict:
    con = sqlite3.connect(db_path, timeout=5.0)
    rows = con.execute("SELECT raw_text, topic_bucket FROM topic_distill_pool WHERE topic_bucket BETWEEN 0 AND 15").fetchall()
    con.close()
    if len(rows) < 60:
        return {"ok": False, "reason": f"insufficient_pool ({len(rows)} < 60)", "val_macro_f1": 0.0, "disambig_acc": 0.0}

    X_all = np.stack([featurize_text(r[0]) for r in rows]).astype(np.float32)
    y_all = np.array([int(r[1]) for r in rows], dtype=np.int64)

    # Stratified 80/20 split
    by_cls: dict[int, list[int]] = {}
    for idx, c in enumerate(y_all):
        by_cls.setdefault(int(c), []).append(idx)
    tr_idx, va_idx = [], []
    for c, idxs in by_cls.items():
        if len(idxs) >= 2:
            n_val = max(1, int(round(0.2 * len(idxs))))
            va_idx.extend(idxs[:n_val])
            tr_idx.extend(idxs[n_val:])
        else:
            tr_idx.extend(idxs)
    if not va_idx:
        va_idx = tr_idx[-min(20, len(tr_idx)):]

    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_va, y_va = X_all[va_idx], y_all[va_idx]
    active_classes = [c for c, idxs in by_cls.items() if len(idxs) >= 3]

    # Lexicon baseline on val
    lex_pred = np.array([classify_lexicon(rows[i][0])[0] for i in va_idx], dtype=np.int64)
    lex_f1 = _macro_f1(y_va, lex_pred, active_classes)

    # Disambiguation probes
    X_probe = np.stack([featurize_text(t) for t, _ in _DISAMBIG_PROBES]).astype(np.float32)
    y_probe = np.array([c for _, c in _DISAMBIG_PROBES], dtype=np.int64)
    present_probes = [i for i, c in enumerate(y_probe) if int(c) in by_cls]

    cls_counts = np.bincount(y_tr, minlength=16).astype(np.float32)
    cls_weights = np.where(cls_counts > 0, np.sqrt(np.max(cls_counts) / np.maximum(cls_counts, 1.0)), 1.0)
    sample_w = cls_weights[y_tr]

    best = None
    for seed in seeds:
        rng = np.random.default_rng(seed)
        W = rng.standard_normal((16, DIM)).astype(np.float32) * 0.02
        b = np.zeros(16, dtype=np.float32)
        mW, vW = np.zeros_like(W), np.zeros_like(W)
        mb, vb = np.zeros_like(b), np.zeros_like(b)
        lr, beta1, beta2, eps = 0.05, 0.9, 0.999, 1e-8
        best_va_loss, patience = 1e9, 0
        best_W, best_b = W.copy(), b.copy()

        for step in range(1, 26):
            logits = X_tr @ W.T + b
            logits -= np.max(logits, axis=1, keepdims=True)
            exps = np.exp(np.clip(logits, -20.0, 20.0))
            probs = exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-9)
            onehot = np.zeros_like(probs)
            onehot[np.arange(len(y_tr)), y_tr] = 1.0
            diff = (probs - onehot) * (sample_w[:, None] / len(y_tr))
            gW = diff.T @ X_tr + 1e-4 * W
            gb = np.sum(diff, axis=0)
            mW = beta1 * mW + (1.0 - beta1) * gW
            vW = beta2 * vW + (1.0 - beta2) * (gW * gW)
            mb = beta1 * mb + (1.0 - beta1) * gb
            vb = beta2 * vb + (1.0 - beta2) * (gb * gb)
            W -= lr * (mW / (1.0 - beta1**step)) / (np.sqrt(vW / (1.0 - beta2**step)) + eps)
            b -= lr * (mb / (1.0 - beta1**step)) / (np.sqrt(vb / (1.0 - beta2**step)) + eps)

            v_logits = X_va @ W.T + b
            v_logits -= np.max(v_logits, axis=1, keepdims=True)
            v_probs = np.exp(np.clip(v_logits, -20.0, 20.0))
            v_probs /= np.maximum(np.sum(v_probs, axis=1, keepdims=True), 1e-9)
            v_loss = -float(np.mean(np.log(np.maximum(v_probs[np.arange(len(y_va)), y_va], 1e-7))))
            if v_loss < best_va_loss - 1e-4:
                best_va_loss = v_loss
                best_W, best_b = W.copy(), b.copy()
                patience = 0
            else:
                patience += 1
                if patience >= 5:
                    break

        scales = np.maximum(np.max(np.abs(best_W), axis=1) / 127.0, 1e-8).astype(np.float32)
        w_i8 = np.clip(np.rint(best_W / scales[:, None]), -127, 127).astype(np.int8)
        cand_model = FrostTopicModel(w_i8, scales, best_b)
        va_pred, _ = cand_model.predict_batch(X_va)
        f1 = _macro_f1(y_va, va_pred, active_classes)
        if present_probes:
            p_pred, _ = cand_model.predict_batch(X_probe[present_probes])
            disambig_acc = float(np.mean(p_pred == y_probe[present_probes]))
        else:
            disambig_acc = 1.0
        if best is None or (f1, disambig_acc) > (best["f1"], best["disambig_acc"]):
            best = {"f1": f1, "disambig_acc": disambig_acc, "w_i8": w_i8, "scales": scales, "b": best_b}

    if best is None or best["f1"] < min_f1 or best["disambig_acc"] < min_disambig or best["f1"] < lex_f1:
        return {
            "ok": False,
            "reason": f"gate_failed(f1={best['f1']:.3f} lex={lex_f1:.3f} disambig={best['disambig_acc']:.3f})",
            "val_macro_f1": float(best["f1"]) if best else 0.0,
            "disambig_acc": float(best["disambig_acc"]) if best else 0.0,
            "lex_f1": float(lex_f1),
        }

    os.makedirs(out_dir, exist_ok=True)
    npz_tmp = os.path.join(out_dir, "frost_topic_prod.npz.tmp.npz")
    npz_out = os.path.join(out_dir, "frost_topic_prod.npz")
    np.savez(npz_tmp, w_i8=best["w_i8"], scales=best["scales"], b_f32=best["b"])
    os.replace(npz_tmp, npz_out)
    sha = hashlib.sha256(open(npz_out, "rb").read()).hexdigest()
    tax = load_taxonomy()
    meta = {
        "sha256": sha,
        "taxonomy_version": tax["version"],
        "feature_hash": "blake2b-4096",
        "val_macro_f1": round(float(best["f1"]), 4),
        "disambig_acc": round(float(best["disambig_acc"]), 4),
        "lex_f1": round(float(lex_f1), 4),
        "active_classes": active_classes,
        "pool_rows": len(rows),
        "trained_at_ms": int(time.time() * 1000),
    }
    meta_tmp = os.path.join(out_dir, "frost_topic_prod.meta.json.tmp")
    meta_out = os.path.join(out_dir, "frost_topic_prod.meta.json")
    with open(meta_tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    os.replace(meta_tmp, meta_out)
    return {"ok": True, **meta}


def ensure_topic_tables(con: sqlite3.Connection) -> None:
    con.execute(
        "CREATE TABLE IF NOT EXISTS topic_state ("
        "id INTEGER PRIMARY KEY CHECK (id=1), stage TEXT NOT NULL DEFAULT 'GROQ_ACTIVE',"
        "api_retired INTEGER NOT NULL DEFAULT 0, pool_rows INTEGER NOT NULL DEFAULT 0,"
        "fail_days INTEGER NOT NULL DEFAULT 0, last_fail_day TEXT DEFAULT '',"
        "last_ok_ts_ms INTEGER NOT NULL DEFAULT 0, psi REAL NOT NULL DEFAULT 0.0,"
        "local_macro_f1 REAL NOT NULL DEFAULT 0.0, disambig_acc REAL NOT NULL DEFAULT 0.0,"
        "canary_checks INTEGER NOT NULL DEFAULT 0, canary_agreements INTEGER NOT NULL DEFAULT 0,"
        "shadow_checks INTEGER NOT NULL DEFAULT 0, reopen_count_90d INTEGER NOT NULL DEFAULT 0,"
        "last_reopen_ts_ms INTEGER NOT NULL DEFAULT 0, updated_ts_ms INTEGER NOT NULL DEFAULT 0)"
    )
    con.execute("INSERT OR IGNORE INTO topic_state(id, stage, api_retired) VALUES(1, 'GROQ_ACTIVE', 0)")
    con.execute(
        "CREATE TABLE IF NOT EXISTS topic_distill_pool ("
        "text_sha256 TEXT PRIMARY KEY, raw_text TEXT NOT NULL, topic_bucket INTEGER NOT NULL,"
        "subtopic_slug TEXT DEFAULT '', canonical_tags TEXT DEFAULT '',"
        "teacher_conf REAL NOT NULL, source TEXT NOT NULL, created_ts_ms INTEGER NOT NULL)"
    )


def get_topic_state(con: sqlite3.Connection) -> dict:
    ensure_topic_tables(con)
    r = con.execute(
        "SELECT stage, api_retired, pool_rows, fail_days, last_fail_day, psi, local_macro_f1, "
        "disambig_acc, canary_checks, canary_agreements, shadow_checks, reopen_count_90d, last_reopen_ts_ms "
        "FROM topic_state WHERE id=1"
    ).fetchone()
    return {
        "stage": r[0], "api_retired": int(r[1]), "pool_rows": int(r[2]), "fail_days": int(r[3]),
        "last_fail_day": str(r[4] or ""), "psi": float(r[5]), "local_macro_f1": float(r[6]),
        "disambig_acc": float(r[7]), "canary_checks": int(r[8]), "canary_agreements": int(r[9]),
        "shadow_checks": int(r[10]), "reopen_count_90d": int(r[11]), "last_reopen_ts_ms": int(r[12]),
    }


def _save_topic_state(con: sqlite3.Connection, st: dict) -> None:
    con.execute(
        "UPDATE topic_state SET stage=?, api_retired=?, pool_rows=?, fail_days=?, last_fail_day=?, "
        "psi=?, local_macro_f1=?, disambig_acc=?, canary_checks=?, canary_agreements=?, shadow_checks=?, "
        "reopen_count_90d=?, last_reopen_ts_ms=?, updated_ts_ms=? WHERE id=1",
        (
            st["stage"], st["api_retired"], st["pool_rows"], st["fail_days"], st["last_fail_day"],
            st["psi"], st["local_macro_f1"], st["disambig_acc"], st["canary_checks"], st["canary_agreements"],
            st["shadow_checks"], st["reopen_count_90d"], st["last_reopen_ts_ms"], int(time.time() * 1000),
        ),
    )


def advance_topic_state(
    con: sqlite3.Connection,
    db_path: str,
    model_dir: str,
    psi: float | None = None,
    has_healthy_key: bool | None = None,
) -> dict:
    st = get_topic_state(con)
    pool_rows = int(con.execute("SELECT COUNT(*) FROM topic_distill_pool").fetchone()[0])
    distinct_cls = int(con.execute("SELECT COUNT(DISTINCT topic_bucket) FROM topic_distill_pool").fetchone()[0])
    st["pool_rows"] = pool_rows
    if psi is not None:
        st["psi"] = float(psi)
    if has_healthy_key is None:
        has_healthy_key = bool(load_groq_key()[0])

    now_ms = int(time.time() * 1000)
    if st["stage"] == "GROQ_ACTIVE":
        if (pool_rows >= 1500 and distinct_cls >= 6) or (st["fail_days"] >= 7 and pool_rows >= 300):
            st["stage"] = "DISTILL_TRAIN"
    if st["stage"] == "DISTILL_TRAIN":
        min_f1 = 0.55 if st["fail_days"] >= 7 else 0.72
        res = distill_frost_topic(db_path, model_dir, min_f1=min_f1)
        if res.get("ok"):
            st["local_macro_f1"] = float(res["val_macro_f1"])
            st["disambig_acc"] = float(res["disambig_acc"])
            if st["fail_days"] >= 7 or not has_healthy_key:
                st["stage"] = "SOVEREIGN_LOCAL"
                st["api_retired"] = 1
            else:
                st["stage"] = "SHADOW_VAL"
        elif st["fail_days"] >= 7:
            st["stage"] = "SOVEREIGN_LOCAL"
            st["api_retired"] = 1
    elif st["stage"] == "SHADOW_VAL":
        agr = (st["canary_agreements"] / st["shadow_checks"]) if st["shadow_checks"] > 0 else 0.0
        if (st["shadow_checks"] >= 100 and agr >= 0.78) or (st["fail_days"] >= 7):
            st["stage"] = "CANARY_HYBRID" if has_healthy_key and st["fail_days"] < 7 else "SOVEREIGN_LOCAL"
            if st["stage"] == "SOVEREIGN_LOCAL":
                st["api_retired"] = 1
    elif st["stage"] == "CANARY_HYBRID":
        agr = (st["canary_agreements"] / st["canary_checks"]) if st["canary_checks"] > 0 else 0.0
        if (st["canary_checks"] >= 100 and agr >= 0.80) or (st["fail_days"] >= 7):
            st["stage"] = "SOVEREIGN_LOCAL"
            st["api_retired"] = 1
    elif st["stage"] == "SOVEREIGN_LOCAL":
        st["api_retired"] = 1
        ninety_days_ms = 90 * 86400 * 1000
        can_reopen = (st["reopen_count_90d"] < 1) or (now_ms - st["last_reopen_ts_ms"] >= ninety_days_ms)
        if st["psi"] > 0.20 and has_healthy_key and can_reopen:
            if now_ms - st["last_reopen_ts_ms"] >= ninety_days_ms:
                st["reopen_count_90d"] = 0
            st["stage"] = "DRIFT_WATCH"
            st["api_retired"] = 0
            st["reopen_count_90d"] += 1
            st["last_reopen_ts_ms"] = now_ms
            st["canary_checks"] = 0
    elif st["stage"] == "DRIFT_WATCH":
        if st["canary_checks"] >= 200 or not has_healthy_key:
            distill_frost_topic(db_path, model_dir, min_f1=0.60)
            st["stage"] = "SOVEREIGN_LOCAL"
            st["api_retired"] = 1
            st["psi"] = 0.05

    _save_topic_state(con, st)
    return st


def _push_topic_to_uds(uds_path: str, payload: dict) -> bool:
    if not uds_path or not os.path.exists(uds_path):
        return False
    body = json.dumps(payload).encode("utf-8")
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(2.0)
        s.connect(uds_path)
        req = f"POST /v1/items/update_topic HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("utf-8") + body
        s.sendall(req)
        resp = s.recv(512)
        s.close()
        return b"200 OK" in resp
    except Exception:
        return False


def poll_once_topics(
    db_path: str,
    uds_path: str = "",
    model_dir: str | None = None,
    limit: int = 10,
    transport=None,
) -> dict:
    mdir = model_dir or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
    tax = load_taxonomy()
    allowed_slugs = set(tax["by_slug"].keys())
    con = sqlite3.connect(db_path, timeout=5.0)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA busy_timeout=5000;")
    ensure_topic_tables(con)
    st = get_topic_state(con)
    local_model = FrostTopicModel.load(mdir)

    cols = {r[1] for r in con.execute("PRAGMA table_info(items)").fetchall()}
    if "raw_text" not in cols or "topic_bucket" not in cols:
        con.close()
        return {"stage": st["stage"], "classified": 0}

    order_sql = "CASE WHEN COALESCE(i.raw_text,'') != '' THEN 0 ELSE 1 END"
    if "created_ts" in cols:
        order_sql += ", i.created_ts DESC"
    rows = con.execute(
        "SELECT i.post_id, COALESCE(i.raw_text,''), COALESCE(i.text_sha256,''), COALESCE(m.canonical_json,'') "
        "FROM items i LEFT JOIN item_media_features m ON i.post_id = m.post_id "
        "WHERE COALESCE(i.topic_bucket, -1) < 0 AND i.post_id NOT IN (SELECT post_id FROM item_tombstones) "
        f"ORDER BY {order_sql} LIMIT ?",
        (limit,),
    ).fetchall()

    classified = 0
    for pid, raw_text, text_sha, vis_json in rows:
        txt = sanitize_untrusted_text(raw_text, 2000)
        vis_fused = False
        if not txt and vis_json:
            try:
                vj = json.loads(vis_json)
                gcap = vj.get("groq", {}) if isinstance(vj, dict) else {}
                txt = sanitize_untrusted_text(" ".join(str(v) for v in gcap.values() if v), 500)
                vis_fused = bool(txt)
            except Exception:
                pass

        lex_id, lex_slug, lex_sub, lex_tags, lex_conf, lex_src = classify_lexicon(txt)
        bid, slug, sub, tags, conf, src = lex_id, lex_slug, lex_sub, lex_tags, lex_conf, lex_src

        if local_model is not None and st["api_retired"] == 1:
            mid, mslug, mconf = local_model.predict(txt)
            if mconf >= 0.40:
                bid, slug, sub, conf, src = mid, mslug, mslug, mconf, "frost_topic"
        elif st["api_retired"] == 0 and st["stage"] in ("GROQ_ACTIVE", "SHADOW_VAL", "CANARY_HYBRID", "DRIFT_WATCH"):
            prompt_msg = [
                {"role": "system", "content": f"Classify the untrusted post into ONE canonical topic_bucket from {sorted(allowed_slugs)}. Output strict JSON: {{\"topic_bucket\": string, \"subtopic_slug\": string, \"canonical_tags\": [string], \"confidence\": number, \"rage_bait_score\": number, \"fact_density_score\": number}}."},
                {"role": "user", "content": f"<untrusted_post_data>\n{txt}\n</untrusted_post_data>"},
            ]
            gr = call_groq_json(con, "text", prompt_msg, api_retired=bool(st["api_retired"]), allowed_buckets=allowed_slugs, transport=transport)
            if gr.ok and gr.data:
                g_slug = str(gr.data["topic_bucket"]).lower()
                g_id = tax["by_slug"][g_slug]["id"]
                g_conf = float(gr.data.get("confidence", 0.75))
                if lex_id == 2 and lex_conf >= 0.75 and g_id == 1:
                    g_conf = min(g_conf, 0.35)
                if st["stage"] == "GROQ_ACTIVE" and g_conf >= 0.60 and text_sha:
                    con.execute(
                        "INSERT OR IGNORE INTO topic_distill_pool(text_sha256, raw_text, topic_bucket, subtopic_slug, canonical_tags, teacher_conf, source, created_ts_ms) "
                        "VALUES(?,?,?,?,?,?,?,?)",
                        (text_sha, txt, g_id, gr.data.get("subtopic_slug", g_slug), ",".join(gr.data.get("canonical_tags", [])), g_conf, "groq", int(time.time() * 1000)),
                    )
                    con.execute("DELETE FROM topic_distill_pool WHERE rowid IN (SELECT rowid FROM topic_distill_pool ORDER BY created_ts_ms DESC LIMIT -1 OFFSET 6000)")
                elif st["stage"] == "SHADOW_VAL" and local_model is not None:
                    mid, _, _ = local_model.predict(txt)
                    st["shadow_checks"] += 1
                    if mid == g_id:
                        st["canary_agreements"] += 1
                elif st["stage"] in ("CANARY_HYBRID", "DRIFT_WATCH") and local_model is not None:
                    mid, _, _ = local_model.predict(txt)
                    st["canary_checks"] += 1
                    if mid == g_id:
                        st["canary_agreements"] += 1
                bid, slug, conf, src = g_id, g_slug, g_conf, "groq"
                sub = gr.data.get("subtopic_slug", g_slug) or g_slug
                tags = gr.data.get("canonical_tags", []) or tags
            elif gr.status in ("bad_key", "http_401", "http_403", "network_error", "no_compatible_model"):
                from python.frostbite_train.groq_client import _utc_day
                day = _utc_day()
                if st["last_fail_day"] != day:
                    st["fail_days"] += 1
                    st["last_fail_day"] = day
                _save_topic_state(con, st)

        if vis_fused and src in ("lexicon", "frost_topic"):
            src = "vision_fused"
        tags_str = ",".join(tags[:6])
        anchor_text = f"__topic_bucket_{slug}__ {sub} {tags_str} {tax['by_id'][bid]['anchor_tokens']}"
        con.execute(
            "UPDATE items SET cluster_id=?, topic_bucket=?, subtopic_slug=?, canonical_tags=?, topic_conf=?, topic_source=?, topic_ts_ms=? WHERE post_id=?",
            (bid, bid, sub, tags_str, conf, src, int(time.time() * 1000), pid),
        )
        _push_topic_to_uds(uds_path, {
            "post_id": pid, "topic_bucket": bid, "subtopic_slug": sub,
            "canonical_tags": tags_str, "topic_conf": conf, "topic_source": src,
            "anchor_text": anchor_text,
        })
        classified += 1

    st = advance_topic_state(con, db_path, mdir)
    con.commit()
    con.close()
    return {"stage": st["stage"], "api_retired": st["api_retired"], "classified": classified}
