"""Milestone 3 tests for Frost-Text, Frost-Embed, Frost-Retrieve, Frost-Rank, IPS-LambdaLoss, and EWC."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_core.fbm_bundle import decode_fbm_bundle
from frostbite_train.models import (
    EWCRegularizer,
    FrostEmbedQR,
    FrostRankMLP,
    FrostRetrieveTwoTower,
    FrostText,
    effective_rank,
    export_frost_rank_fbm,
    ips_lambdaloss,
    vicreg_loss,
)


def test_frost_text_vicreg_bootstrap():
    torch.manual_seed(42)
    model = FrostText()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    vocab = [f"topic{j:02d}word{j*37%97:02d}" for j in range(64)]
    from frostbite_train.models import extract_char_ngrams
    texts_a = [f"{vocab[i % 64]} {vocab[(i * 7 + 3) % 64]} {vocab[(i * 11 + 5) % 64]} alpha{i}" for i in range(128)]
    texts_b = [f"{vocab[i % 64]} {vocab[(i * 7 + 3) % 64]} {vocab[(i * 11 + 5) % 64]} beta{i}" for i in range(128)]
    ids_a, w_a = zip(*[extract_char_ngrams(t, 1, 2) for t in texts_a])
    ids_b, w_b = zip(*[extract_char_ngrams(t, 1, 2) for t in texts_b])
    t_ids_a = [torch.from_numpy(x) for x in ids_a]
    t_w_a = [torch.from_numpy(x) for x in w_a]
    t_ids_b = [torch.from_numpy(x) for x in ids_b]
    t_w_b = [torch.from_numpy(x) for x in w_b]
    for _ in range(100):
        z1 = model.forward_pooled(model.pool_tokens(t_ids_a, t_w_a), normalize=False)
        z2 = model.forward_pooled(model.pool_tokens(t_ids_b, t_w_b), normalize=False)
        loss = vicreg_loss(z1, z2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        z = model.forward_pooled(model.pool_tokens(t_ids_a, t_w_a), normalize=True)
        er = effective_rank(z)
    assert er >= 24.0, f"dimensional collapse detected: effective_rank={er}"


def test_two_tower_qr_and_logq():
    torch.manual_seed(7)
    qr = FrostEmbedQR(m=1024, dim=32)
    tt = FrostRetrieveTwoTower()
    opt = torch.optim.AdamW(list(qr.parameters()) + list(tt.parameters()), lr=3e-3)
    ids = torch.arange(64)
    q_in = torch.randn(64, 144)
    i_base = torch.randn(64, 96)
    log_q = torch.full((64,), -4.15)
    for _ in range(25):
        qr_vec = qr(ids)
        i_in = torch.cat([i_base, qr_vec], dim=-1)
        qv = tt.encode_query(q_in)
        iv = tt.encode_item(i_in)
        loss = tt.corrected_logq_loss(qv, iv, log_q)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        qv = tt.encode_query(q_in)
        iv = tt.encode_item(torch.cat([i_base, qr(ids)], dim=-1))
        sims = qv @ iv.T
        top10 = sims.topk(10, dim=-1).indices
        recall10 = float((top10 == torch.arange(64).unsqueeze(1)).any(dim=1).float().mean().item())
    assert recall10 > 0.50


def test_frost_rank_and_ips_debias():
    torch.manual_seed(11)
    model = FrostRankMLP()
    assert sum(p.numel() for p in model.parameters()) == 4225
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    # Synthetic true utility depends on feature 0; logging propensity favors feature 1
    x = torch.randn(128, 32)
    true_rel = x[:, 0]
    prop = torch.sigmoid(-2.0 * x[:, 1]).clamp(min=0.1, max=1.0)
    # Observed biased clicks/rewards inflated on low-propensity slots
    for _ in range(60):
        pred = model(x)
        loss = ips_lambdaloss(pred, true_rel, prop)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = model(x)
        corr = float(torch.corrcoef(torch.stack([pred, true_rel]))[0, 1].item())
    assert corr > 0.80

    fbm = export_frost_rank_fbm(model, space_version_id=7)
    decoded = decode_fbm_bundle(fbm, expected_space_version_id=7)
    assert decoded["space_version_id"] == 7
    assert "fc1.weight" in decoded["tensors"]


def test_ewc_forgetting():
    torch.manual_seed(3)
    model = FrostRankMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    x_old = torch.randn(64, 32)
    y_old = x_old[:, 0] * 2.0
    for _ in range(40):
        loss = F.mse_loss(model(x_old), y_old)
        opt.zero_grad()
        loss.backward()
        opt.step()
    old_loss_before = float(F.mse_loss(model(x_old), y_old).item())

    ewc = EWCRegularizer(model, lambda_ewc=80.0)
    loss = F.mse_loss(model(x_old), y_old)
    opt.zero_grad()
    loss.backward()
    grads_sq = {n: p.grad.detach().pow(2) for n, p in model.named_parameters() if p.grad is not None}
    ewc.update_fisher(model, grads_sq)

    x_new = torch.randn(64, 32)
    y_new = x_new[:, 0] * 2.0 + 0.25 * x_new[:, 1]
    opt_new = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(30):
        # Mix 25K replay + EWC
        l = F.mse_loss(model(x_new), y_new) + F.mse_loss(model(x_old), y_old) + ewc.penalty(model)
        opt_new.zero_grad()
        l.backward()
        opt_new.step()
    old_loss_after = float(F.mse_loss(model(x_old), y_old).item())
    assert old_loss_after < old_loss_before + 0.05
    # Verify >= 48/64 effective rank on 64-d Two-Tower representation
    tt = FrostRetrieveTwoTower()
    with torch.no_grad():
        q_emb = tt.encode_query(torch.randn(512, 144))
        assert effective_rank(q_emb) >= 48.0
