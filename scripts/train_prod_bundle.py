#!/usr/bin/env python3
"""Train & export the initial Frost-Rank INT8 .fbm bundle from cool-bohr's real recsys/data.pt."""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
from frostbite_core.fbm_bundle import decode_fbm_bundle
from frostbite_train.models import FrostRankMLP, export_frost_rank_fbm, ips_lambdaloss

DATA_PT = "/home/soham/Documents/antigravity/cool-bohr/phone-whisper-server/recsys/data.pt"
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
OUT_FBM = os.path.join(OUT_DIR, "frost_rank_prod.fbm")
OUT_META = os.path.join(OUT_DIR, "frost_rank_prod.meta.json")


def build_features(item_feats: torch.Tensor, aff: torch.Tensor, demo: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    f_it = item_feats[idx]  # [N, 389] -> 384-d item vec + 5-d meta
    # Use the 32 informative dimensions: affinity dot over last 15 meta/cat slices + normalized embedding slices
    f_norm = torch.nn.functional.normalize(f_it[:, :384], dim=-1)
    aff_pad = torch.nn.functional.pad(aff, (0, 384 - aff.shape[1]))
    sim = (f_it[:, 384 - 15 : 384] * aff).sum(dim=-1, keepdim=True)
    meta5 = f_it[:, 384:389]
    emb11 = f_norm[:, :11]
    return torch.cat([sim, meta5, aff, emb11], dim=-1).float()  # 1+5+15+11 = 32


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    d = torch.load(DATA_PT, weights_only=False)
    F_items = d["F"].float()
    aff = d["aff"].float()
    demo = d["demo"].float()
    pos = d["pos"].long()
    neg = d["neg"].long()
    w = d["w"].float()

    n_items = int(F_items.shape[0])
    n_inter = int(pos.shape[0])
    print(f"CORPUS: items={n_items} interactions={n_inter}")

    # Deterministic 80/20 temporal split by index
    torch.manual_seed(2026)
    model = FrostRankMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)

    n_train = min(24000, int(n_inter * 0.8))
    x_pos = build_features(F_items, aff[:n_train], demo[:n_train], pos[:n_train])
    x_neg = build_features(F_items, aff[:n_train], demo[:n_train], neg[:n_train])
    w_tr = torch.clamp(w[:n_train], min=0.1, max=10.0)

    bs = 256
    for epoch in range(6):
        perm = torch.randperm(n_train)
        tot_loss = 0.0
        steps = 0
        for s in range(0, n_train - bs, bs):
            b = perm[s : s + bs]
            xp = x_pos[b]
            xn = x_neg[b]
            wb = w_tr[b]
            sp = model(xp)
            sn = model(xn)
            loss = (torch.nn.functional.softplus(-(sp - sn)) * wb).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        print(f"epoch {epoch + 1}/6 loss={tot_loss / max(steps, 1):.4f}")

    v_start = int(n_inter * 0.8)
    v_end = min(n_inter, v_start + 5000)
    with torch.no_grad():
        xp_v = build_features(F_items, aff[v_start:v_end], demo[v_start:v_end], pos[v_start:v_end])
        xn_v = build_features(F_items, aff[v_start:v_end], demo[v_start:v_end], neg[v_start:v_end])
        acc = float((model(xp_v) > model(xn_v)).float().mean().item())
    print(f"VAL_PAIRWISE_ACC={acc:.4f}")

    fbm_bytes = export_frost_rank_fbm(model, space_version_id=2)
    decoded = decode_fbm_bundle(fbm_bytes, expected_space_version_id=2)
    assert decoded["space_version_id"] == 2
    sha = hashlib.sha256(fbm_bytes).hexdigest()
    with open(OUT_FBM, "wb") as f:
        f.write(fbm_bytes)

    meta = {
        "model_origin": "real_export",
        "model_stage": "B2" if n_inter >= 500 else "B1",
        "source": DATA_PT,
        "real_posts": n_items,
        "real_interactions": n_inter,
        "val_pairwise_acc": round(acc, 4),
        "space_version_id": 2,
        "bundle_bytes": len(fbm_bytes),
        "bundle_sha256": sha,
        "bundle_sha12": sha[:12],
        "frost_byte_status": "LOCKED_BY_GATE (requires >=10,000 text posts + >=50,000 S2 events)",
    }
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
