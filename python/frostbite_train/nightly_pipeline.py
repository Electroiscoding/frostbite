"""CLI nightly trainer for Frost-Rank (32->64->32->1 SiLU MLP) in pure NumPy + SQLite WAL."""
from __future__ import annotations
import argparse, hashlib, json, os, sqlite3, sys, time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from python.frostbite_core.fbm_bundle import FLAG_ALIGNED_64B, FLAG_INT8_SYM, decode_fbm_bundle, encode_fbm_bundle


def _silu(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return x * s


def _silu_grad(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return s * (1.0 + x * (1.0 - s))


def _quant_sym_i8(arr: np.ndarray):
    arr = arr.astype(np.float32)
    scales = np.maximum(np.max(np.abs(arr), axis=1) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(arr / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def _item_feat(vec_blob: bytes | None, cluster_id: int, bridge: float, rage: float, created_ms: int, now_ms: int) -> np.ndarray:
    f = np.zeros(32, dtype=np.float32)
    age_hr = max(0.0, (now_ms - created_ms) / 3600000.0)
    f[0] = 0.25
    f[1] = float(np.exp(-age_hr / 24.0))
    f[2] = float(bridge)
    f[3] = float(rage)
    f[4] = 0.0
    f[5] = float(cluster_id % 16) / 16.0
    if vec_blob and len(vec_blob) >= 26:
        v = np.frombuffer(vec_blob[:26], dtype=np.int8).astype(np.float32) / 127.0
        f[6:32] = v
    return f


def _load_init_weights(seed_bundle: str | None) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    w = {
        "net.0.weight": (rng.standard_normal((64, 32)).astype(np.float32) * 0.1),
        "net.0.bias": np.zeros((64,), dtype=np.float32),
        "net.2.weight": (rng.standard_normal((32, 64)).astype(np.float32) * 0.1),
        "net.2.bias": np.zeros((32,), dtype=np.float32),
        "net.4.weight": (rng.standard_normal((1, 32)).astype(np.float32) * 0.1),
        "net.4.bias": np.zeros((1,), dtype=np.float32),
    }
    if seed_bundle and os.path.exists(seed_bundle):
        try:
            dec = decode_fbm_bundle(open(seed_bundle, "rb").read())
            tensors = dec["tensors"]
            for k in w:
                if k in tensors:
                    arr, sc = tensors[k]
                    w[k] = (arr.astype(np.float32) * sc[:, None]) if sc is not None else arr.astype(np.float32)
            w["_prev_ver"] = np.array([int(dec["space_version_id"])], dtype=np.int64)
        except Exception:
            pass
    return w


def _forward(x: np.ndarray, w: dict[str, np.ndarray]):
    z0 = x @ w["net.0.weight"].T + w["net.0.bias"]
    a0 = _silu(z0)
    z1 = a0 @ w["net.2.weight"].T + w["net.2.bias"]
    a1 = _silu(z1)
    out = (a1 @ w["net.4.weight"].T + w["net.4.bias"]).ravel()
    return out, (x, z0, a0, z1, a1)


def _fit_em_dwell_cutoff(samples: list[float]) -> float:
    if len(samples) < 50:
        return 5000.0
    x = np.log1p(np.clip(np.asarray(samples, dtype=np.float64), 100.0, 120000.0))
    mu = np.array([np.percentile(x, 25), np.percentile(x, 75)], dtype=np.float64)
    var = np.array([max(np.var(x), 0.1), max(np.var(x), 0.1)], dtype=np.float64)
    pi = np.array([0.5, 0.5], dtype=np.float64)
    for _ in range(15):
        p0 = pi[0] * np.exp(-0.5 * ((x - mu[0]) ** 2) / var[0]) / np.sqrt(2.0 * np.pi * var[0])
        p1 = pi[1] * np.exp(-0.5 * ((x - mu[1]) ** 2) / var[1]) / np.sqrt(2.0 * np.pi * var[1])
        denom = np.maximum(p0 + p1, 1e-12)
        g1 = p1 / denom
        g0 = 1.0 - g1
        s0, s1 = max(float(np.sum(g0)), 1e-6), max(float(np.sum(g1)), 1e-6)
        pi = np.array([s0 / len(x), s1 / len(x)])
        mu = np.array([float(np.sum(g0 * x) / s0), float(np.sum(g1 * x) / s1)])
        var = np.array([max(float(np.sum(g0 * ((x - mu[0]) ** 2)) / s0), 0.05), max(float(np.sum(g1 * ((x - mu[1]) ** 2)) / s1), 0.05)])
    cutoff_ms = float(np.expm1(0.5 * (mu[0] + mu[1])))
    return float(np.clip(cutoff_ms, 2000.0, 15000.0))


def _qr_bucket(uid: str) -> tuple[int, int]:
    h = int.from_bytes(hashlib.blake2b(uid.encode("utf-8"), digest_size=8).digest(), "little")
    return (h >> 6) & 63, h & 63


def _train_embed_retrieve(ret_pairs: list[tuple[str, np.ndarray, np.ndarray]], total_items: int):
    n = len(ret_pairs)
    split = max(1, int(0.8 * n))
    train_p, val_p = ret_pairs[:split], ret_pairs[split:]
    if len(val_p) < 5:
        val_p = train_p[-min(20, len(train_p)):]

    rng = np.random.default_rng(1337)
    q_tbl = rng.standard_normal((64, 32)).astype(np.float32) * 0.05
    r_tbl = rng.standard_normal((64, 32)).astype(np.float32) * 0.05
    qt_w1 = rng.standard_normal((96, 144)).astype(np.float32) * 0.05
    qt_b1 = np.zeros((96,), dtype=np.float32)
    qt_w2 = rng.standard_normal((64, 96)).astype(np.float32) * 0.05
    qt_b2 = np.zeros((64,), dtype=np.float32)
    total_norm = float(min(total_items, 10000)) / 10000.0

    def _build_batch(batch):
        u_effs = np.stack([b[1] for b in batch]).astype(np.float32)
        tgts = np.stack([b[2] for b in batch]).astype(np.float32)
        tgts = tgts / np.maximum(np.linalg.norm(tgts, axis=1, keepdims=True), 1e-6)
        q_idx = np.array([_qr_bucket(b[0])[0] for b in batch], dtype=np.int64)
        r_idx = np.array([_qr_bucket(b[0])[1] for b in batch], dtype=np.int64)
        return u_effs, tgts, q_idx, r_idx

    u_tr, t_tr, qi_tr, ri_tr = _build_batch(train_p)
    u_va, t_va, qi_va, ri_va = _build_batch(val_p)

    def _eval_cos(u_b, t_b, qi_b, ri_b):
        qr_raw = np.concatenate([q_tbl[qi_b] * r_tbl[ri_b], q_tbl[qi_b] + r_tbl[ri_b]], axis=1)
        qr_u = qr_raw / np.maximum(np.linalg.norm(qr_raw, axis=1, keepdims=True), 1e-6)
        x = np.zeros((len(u_b), 144), dtype=np.float32)
        x[:, :64] = u_b
        x[:, 64:128] = qr_u
        x[:, 128] = total_norm
        a1 = _silu(x @ qt_w1.T + qt_b1)
        out = a1 @ qt_w2.T + qt_b2
        out_n = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
        return float(np.mean(np.sum(out_n * t_b, axis=1)))

    val_cos_before = _eval_cos(u_va, t_va, qi_va, ri_va)
    params = {"q": q_tbl, "r": r_tbl, "w1": qt_w1, "b1": qt_b1, "w2": qt_w2, "b2": qt_b2}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(val) for k, val in params.items()}
    lr, beta1, beta2, eps = 8e-3, 0.9, 0.999, 1e-8

    for step in range(1, 31):
        qr_half = params["q"][qi_tr] * params["r"][ri_tr]
        qr_sum = params["q"][qi_tr] + params["r"][ri_tr]
        qr_raw = np.concatenate([qr_half, qr_sum], axis=1)
        qr_norm = np.maximum(np.linalg.norm(qr_raw, axis=1, keepdims=True), 1e-6)
        qr_u = qr_raw / qr_norm
        x = np.zeros((len(u_tr), 144), dtype=np.float32)
        x[:, :64] = u_tr
        x[:, 64:128] = qr_u
        x[:, 128] = total_norm
        z1 = x @ params["w1"].T + params["b1"]
        a1 = _silu(z1)
        out = a1 @ params["w2"].T + params["b2"]
        out_norm = np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
        out_n = out / out_norm
        dots = np.sum(out_n * t_tr, axis=1, keepdims=True)
        g_out_n = -t_tr / len(u_tr)
        g_out = (g_out_n - out_n * np.sum(g_out_n * out_n, axis=1, keepdims=True)) / out_norm

        gw2 = g_out.T @ a1
        gb2 = np.sum(g_out, axis=0)
        dz1 = (g_out @ params["w2"]) * _silu_grad(z1)
        gw1 = dz1.T @ x
        gb1 = np.sum(dz1, axis=0)
        dx = dz1 @ params["w1"]
        g_qru = dx[:, 64:128]
        g_qr = (g_qru - qr_u * np.sum(g_qru * qr_u, axis=1, keepdims=True)) / qr_norm
        gq_row = g_qr[:, :32] * params["r"][ri_tr] + g_qr[:, 32:]
        gr_row = g_qr[:, :32] * params["q"][qi_tr] + g_qr[:, 32:]
        gq = np.zeros_like(params["q"])
        gr = np.zeros_like(params["r"])
        np.add.at(gq, qi_tr, gq_row)
        np.add.at(gr, ri_tr, gr_row)

        grads = {"q": gq, "r": gr, "w1": gw1, "b1": gb1, "w2": gw2, "b2": gb2}
        for k in params:
            g = grads[k] + 1e-4 * params[k]
            m[k] = beta1 * m[k] + (1.0 - beta1) * g
            v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
            mhat = m[k] / (1.0 - beta1**step)
            vhat = v[k] / (1.0 - beta2**step)
            params[k] -= lr * mhat / (np.sqrt(vhat) + eps)

    val_cos_after = _eval_cos(u_va, t_va, qi_va, ri_va)
    if val_cos_after <= val_cos_before or val_cos_after <= 0.15:
        return None, val_cos_before, val_cos_after
    out_tensors = {
        "qr_q_table": _quant_sym_i8(params["q"]),
        "qr_r_table": _quant_sym_i8(params["r"]),
        "qt_fc1.weight": _quant_sym_i8(params["w1"]),
        "qt_fc1.bias": (params["b1"].astype(np.float32), None),
        "qt_fc2.weight": _quant_sym_i8(params["w2"]),
        "qt_fc2.bias": (params["b2"].astype(np.float32), None),
    }
    return out_tensors, val_cos_before, val_cos_after


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--seed-bundle", default="")
    ap.add_argument("--max-ram-mb", type=int, default=512)
    ap.add_argument("--max-soc-c", type=int, default=52)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.bundle_dir, exist_ok=True)
    if not os.path.exists(args.db):
        print(f"nightly_pipeline: SKIP_NO_DB ({args.db})")
        return 0
    con = sqlite3.connect(args.db, timeout=5.0)
    since_ms = int((time.time() - 86400) * 1000)
    events_24h = con.execute("SELECT COUNT(*) FROM events WHERE server_ts_ms >= ?", (since_ms,)).fetchone()[0]
    total_events = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    total_items = con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    fb_gate = "ACTIVE" if (total_items >= 10000 and total_events >= 50000) else "LOCKED"
    if events_24h < 200 and not args.force:
        con.close()
        print(f"nightly_pipeline: SKIP_MIN_ACTIVITY (events_24h={events_24h} < 200) frost_byte_gate={fb_gate}")
        return 0

    now_ms = int(time.time() * 1000)
    raw_items = con.execute("SELECT post_id, vec_int8, cluster_id, bridge_score, rage_penalty, created_ts FROM items LIMIT 5000").fetchall()
    items = {
        r[0]: _item_feat(r[1], int(r[2] or 0), float(r[3] or 0.0), float(r[4] or 0.0), int(r[5] or now_ms), now_ms)
        for r in raw_items
    }
    items_vec64 = {
        r[0]: (np.frombuffer(r[1][:64], dtype=np.int8).astype(np.float32) / 127.0 if (r[1] and len(r[1]) >= 64) else np.zeros(64, dtype=np.float32))
        for r in raw_items
    }
    ev_cols = {r[1] for r in con.execute("PRAGMA table_info(events)").fetchall()}
    sel_uid = "user_id" if "user_id" in ev_cols else "''"
    sel_watch = "watch_ms" if "watch_ms" in ev_cols else "0"
    sel_dur = "duration_ms" if "duration_ms" in ev_cols else "0"
    ev_rows = con.execute(f"SELECT {sel_uid}, post_id, event_type, dwell_ms, {sel_watch}, {sel_dur} FROM events ORDER BY server_ts_ms DESC LIMIT 10000").fetchall()
    con.close()

    dwell_samples = [
        max(float(dw or 0), float(wm or 0))
        for _, _, et, dw, wm, _ in ev_rows
        if str(et or "").lower() in ("dwell", "video_watch", "watch") and max(float(dw or 0), float(wm or 0)) > 0.0
    ]
    dwell_cutoff = _fit_em_dwell_cutoff(dwell_samples)

    pos_feats, neg_feats, weights = [], [], []
    video_pos_pairs = 0
    user_history: dict[str, list[np.ndarray]] = {}
    ret_pairs: list[tuple[str, np.ndarray, np.ndarray]] = []
    all_pids = list(items.keys())
    rng = np.random.default_rng(int(time.time()) & 0xFFFF)
    for uid, pid, etype, dwell_ms, watch_ms, duration_ms in ev_rows:
        if pid not in items or not all_pids:
            continue
        et = str(etype or "").lower()
        dwell_v = float(dwell_ms or 0)
        watch_v = float(watch_ms or 0)
        dur_v = float(duration_ms or 0)
        is_video_pos = (watch_v >= dwell_cutoff) or (dur_v > 0.0 and (watch_v / dur_v) >= 0.45)
        is_pos = et in ("save", "reply", "share", "like") or (et == "dwell" and (dwell_v >= dwell_cutoff or is_video_pos)) or (et in ("video_watch", "watch") and is_video_pos)
        is_neg = et in ("hide", "report", "dislike")
        if is_pos:
            if is_video_pos:
                video_pos_pairs += 1
            neg_pid = all_pids[int(rng.integers(0, len(all_pids)))]
            if neg_pid != pid:
                pos_feats.append(items[pid])
                neg_feats.append(items[neg_pid])
                weights.append(2.0 if et in ("save", "reply", "share") else 1.0)
            uid_s = str(uid or "")
            v64 = items_vec64.get(pid)
            if uid_s and v64 is not None and float(np.linalg.norm(v64)) > 1e-3:
                hist = user_history.get(uid_s, [])
                u_eff = np.mean(hist[-8:], axis=0) if hist else v64.copy()
                u_eff = u_eff / max(float(np.linalg.norm(u_eff)), 1e-6)
                ret_pairs.append((uid_s, u_eff, v64))
                hist.append(v64)
                user_history[uid_s] = hist
        elif is_neg:
            pos_pid = all_pids[int(rng.integers(0, len(all_pids)))]
            if pos_pid != pid:
                pos_feats.append(items[pos_pid])
                neg_feats.append(items[pid])
                weights.append(1.5)

    if len(pos_feats) < 10:
        print(f"nightly_pipeline: SKIP_INSUFFICIENT_PAIRS (pairs={len(pos_feats)} < 10)")
        return 0

    Xp = np.stack(pos_feats).astype(np.float32)
    Xn = np.stack(neg_feats).astype(np.float32)
    W = np.array(weights, dtype=np.float32)

    seed_path = args.seed_bundle or os.path.join(os.path.dirname(os.path.abspath(args.bundle_dir)), "models", "frost_rank_prod.fbm")
    w = _load_init_weights(seed_path)
    prev_ver = int(w.pop("_prev_ver", np.array([2]))[0])
    m = {k: np.zeros_like(v) for k, v in w.items()}
    v = {k: np.zeros_like(val) for k, val in w.items()}
    lr, beta1, beta2, eps = 3e-3, 0.9, 0.999, 1e-8

    def loss_and_acc():
        sp, _ = _forward(Xp, w)
        sn, _ = _forward(Xn, w)
        diff = sp - sn
        l = float(np.mean(np.log1p(np.exp(-np.clip(diff, -20.0, 20.0))) * W))
        acc = float(np.mean(diff > 0.0))
        return l, acc

    loss0, acc0 = loss_and_acc()
    step = 0
    for _epoch in range(12):
        step += 1
        sp, cp = _forward(Xp, w)
        sn, cn = _forward(Xn, w)
        diff = sp - sn
        sig = 1.0 / (1.0 + np.exp(np.clip(diff, -20.0, 20.0)))
        g_diff = -(sig * W) / len(Xp)
        grads = {k: np.zeros_like(val) for k, val in w.items()}
        for x_b, cache, g_out in ((Xp, cp, g_diff), (Xn, cn, -g_diff)):
            _, z0, a0, z1, a1 = cache
            grads["net.4.weight"] += g_out[:, None].T @ a1
            grads["net.4.bias"] += np.sum(g_out, axis=0)
            da1 = g_out[:, None] @ w["net.4.weight"]
            dz1 = da1 * _silu_grad(z1)
            grads["net.2.weight"] += dz1.T @ a0
            grads["net.2.bias"] += np.sum(dz1, axis=0)
            da0 = dz1 @ w["net.2.weight"]
            dz0 = da0 * _silu_grad(z0)
            grads["net.0.weight"] += dz0.T @ x_b
            grads["net.0.bias"] += np.sum(dz0, axis=0)
        for k in w:
            g = grads[k] + 1e-4 * w[k]
            m[k] = beta1 * m[k] + (1.0 - beta1) * g
            v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
            mhat = m[k] / (1.0 - beta1**step)
            vhat = v[k] / (1.0 - beta2**step)
            w[k] -= lr * mhat / (np.sqrt(vhat) + eps)
    loss1, acc1 = loss_and_acc()

    tensors = {}
    for k, arr in w.items():
        if "weight" in k:
            q, sc = _quant_sym_i8(arr)
            tensors[k] = (q, sc)
        else:
            tensors[k] = (arr.astype(np.float32), None)
    embed_ret_gate = (total_items >= 250 and total_events >= 500 and len(ret_pairs) >= 40)
    embed_ret_active = False
    val_cos_before, val_cos_after = 0.0, 0.0
    if embed_ret_gate:
        ret_tensors, val_cos_before, val_cos_after = _train_embed_retrieve(ret_pairs, total_items)
        if ret_tensors is not None:
            tensors.update(ret_tensors)
            embed_ret_active = True
    new_ver = prev_ver + 1
    blob = encode_fbm_bundle(tensors=tensors, model_kind=4, space_version_id=new_ver, private_key_pem=None, flags=FLAG_INT8_SYM | FLAG_ALIGNED_64B)
    sha = hashlib.sha256(blob).hexdigest()
    out_path = os.path.join(args.bundle_dir, f"frost_rank_v{new_ver}_{int(time.time())}.fbm")
    with open(out_path, "wb") as f:
        f.write(blob)
    meta = {"bundle_path": out_path, "bundle_sha256": sha, "space_version_id": new_ver, "pairs": len(pos_feats), "video_pos_pairs": video_pos_pairs, "dwell_cutoff_ms": dwell_cutoff, "loss_before": loss0, "loss_after": loss1, "acc_before": acc0, "acc_after": acc1, "embed_retrieve_active": embed_ret_active, "val_cos_before": val_cos_before, "val_cos_after": val_cos_after, "frost_byte_gate": fb_gate}
    with open(out_path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(f"nightly_pipeline: TRAINED pairs={len(pos_feats)} video_pos_pairs={video_pos_pairs} dwell_cutoff_ms={dwell_cutoff:.1f} loss={loss0:.4f}->{loss1:.4f} acc={acc0:.4f}->{acc1:.4f} val_cos={val_cos_before:.4f}->{val_cos_after:.4f} ver={new_ver} sha256={sha[:12]} embed_retrieve={embed_ret_active} frost_byte_gate={fb_gate} bundle={out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
