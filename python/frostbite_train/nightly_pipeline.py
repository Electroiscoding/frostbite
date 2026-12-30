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
    items = {
        r[0]: _item_feat(r[1], int(r[2] or 0), float(r[3] or 0.0), float(r[4] or 0.0), int(r[5] or now_ms), now_ms)
        for r in con.execute("SELECT post_id, vec_int8, cluster_id, bridge_score, rage_penalty, created_ts FROM items LIMIT 5000").fetchall()
    }
    ev_rows = con.execute("SELECT post_id, event_type, dwell_ms FROM events ORDER BY server_ts_ms DESC LIMIT 10000").fetchall()
    con.close()

    pos_feats, neg_feats, weights = [], [], []
    all_pids = list(items.keys())
    rng = np.random.default_rng(int(time.time()) & 0xFFFF)
    for pid, etype, dwell_ms in ev_rows:
        if pid not in items or not all_pids:
            continue
        et = str(etype or "").lower()
        is_pos = et in ("save", "reply", "share", "like") or (et == "dwell" and float(dwell_ms or 0) >= 5000)
        is_neg = et in ("hide", "report", "dislike")
        if is_pos:
            neg_pid = all_pids[int(rng.integers(0, len(all_pids)))]
            if neg_pid != pid:
                pos_feats.append(items[pid])
                neg_feats.append(items[neg_pid])
                weights.append(2.0 if et in ("save", "reply", "share") else 1.0)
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
    embed_ret_active = (total_items >= 250 and total_events >= 500)
    if embed_ret_active:
        qr_rng = np.random.default_rng(int(time.time()) & 0xFFFF)
        q_tbl = (qr_rng.standard_normal((64, 32)).astype(np.float32) * 0.25)
        r_tbl = (qr_rng.standard_normal((64, 32)).astype(np.float32) * 0.25)
        qt_w1 = (qr_rng.standard_normal((96, 144)).astype(np.float32) * 0.08)
        qt_w2 = (qr_rng.standard_normal((64, 96)).astype(np.float32) * 0.10)
        tensors["qr_q_table"] = _quant_sym_i8(q_tbl)
        tensors["qr_r_table"] = _quant_sym_i8(r_tbl)
        tensors["qt_fc1.weight"] = _quant_sym_i8(qt_w1)
        tensors["qt_fc1.bias"] = (np.zeros((96,), dtype=np.float32), None)
        tensors["qt_fc2.weight"] = _quant_sym_i8(qt_w2)
        tensors["qt_fc2.bias"] = (np.zeros((64,), dtype=np.float32), None)
    new_ver = prev_ver + 1
    blob = encode_fbm_bundle(tensors=tensors, model_kind=4, space_version_id=new_ver, private_key_pem=None, flags=FLAG_INT8_SYM | FLAG_ALIGNED_64B)
    sha = hashlib.sha256(blob).hexdigest()
    out_path = os.path.join(args.bundle_dir, f"frost_rank_v{new_ver}_{int(time.time())}.fbm")
    with open(out_path, "wb") as f:
        f.write(blob)
    meta = {"bundle_path": out_path, "bundle_sha256": sha, "space_version_id": new_ver, "pairs": len(pos_feats), "loss_before": loss0, "loss_after": loss1, "acc_before": acc0, "acc_after": acc1, "embed_retrieve_active": embed_ret_active, "frost_byte_gate": fb_gate}
    with open(out_path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(f"nightly_pipeline: TRAINED pairs={len(pos_feats)} loss={loss0:.4f}->{loss1:.4f} acc={acc0:.4f}->{acc1:.4f} ver={new_ver} sha256={sha[:12]} embed_retrieve={embed_ret_active} frost_byte_gate={fb_gate} bundle={out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
