"""Proprietary zero-pretrained-weights micro-models: Frost-Text, Frost-Embed, Frost-Retrieve, Frost-Rank, EWC."""
from __future__ import annotations

import math
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frostbite_core.fbm_bundle import FLAG_ALIGNED_64B, FLAG_INT8_SYM, encode_fbm_bundle
from frostbite_core.text_sanitize import sanitize_text, siphash24


def extract_char_ngrams(text: str, k0: int, k1: int, buckets: int = 16384) -> Tuple[np.ndarray, np.ndarray]:
    """Extract boundary-marked char 3,4,5-grams hashed via keyed SipHash-2-4."""
    clean, _ = sanitize_text(text)
    if not clean:
        return np.array([0], dtype=np.int64), np.array([1.0], dtype=np.float32)
    key16 = struct.pack("<QQ", k0 & 0xFFFFFFFFFFFFFFFF, k1 & 0xFFFFFFFFFFFFFFFF)
    counts: Dict[int, float] = {}
    weights_map = {3: 1.0, 4: 5.0, 5: 10.0}
    for word in clean.split():
        marked = f"^{word}$"
        for n in (3, 4, 5):
            if len(marked) < n:
                continue
            w = weights_map[n]
            for i in range(len(marked) - n + 1):
                ng = marked[i : i + n].encode("utf-8")
                b = siphash24(key16, ng) % buckets
                counts[b] = counts.get(b, 0.0) + w
    if not counts:
        return np.array([0], dtype=np.int64), np.array([1.0], dtype=np.float32)
    ids = np.fromiter(counts.keys(), dtype=np.int64)
    vals = np.array([math.log1p(v) for v in counts.values()], dtype=np.float32)
    return ids, vals


def effective_rank(embeddings: torch.Tensor) -> float:
    """Compute effective rank exp(H(sigma)) of L2-normalized embedding matrix."""
    x = embeddings - embeddings.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s = s[s > 1e-12]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())


def vicreg_loss(z1: torch.Tensor, z2: torch.Tensor, inv_w: float = 25.0, var_w: float = 25.0, cov_w: float = 1.0) -> torch.Tensor:
    inv = F.mse_loss(z1, z2)
    z1c = z1 - z1.mean(dim=0)
    z2c = z2 - z2.mean(dim=0)
    std1 = torch.sqrt(z1c.var(dim=0, unbiased=False) + 1e-4)
    std2 = torch.sqrt(z2c.var(dim=0, unbiased=False) + 1e-4)
    var = 0.5 * (F.relu(1.0 - std1).mean() + F.relu(1.0 - std2).mean())
    n, d = z1.shape
    cov1 = (z1c.T @ z1c) / max(n - 1, 1)
    cov2 = (z2c.T @ z2c) / max(n - 1, 1)
    off = ~torch.eye(d, dtype=torch.bool, device=z1.device)
    cov = (cov1[off].pow(2).sum() + cov2[off].pow(2).sum()) / d
    return inv_w * inv + var_w * var + cov_w * cov


class FrostText(nn.Module):
    """Vocabulary-free SipHash-2-4 subword encoder (16384x32 -> 64 -> 64 unit-norm)."""

    def __init__(self, buckets: int = 16384, emb_dim: int = 32, out_dim: int = 64):
        super().__init__()
        self.buckets = buckets
        self.table = nn.Embedding(buckets, emb_dim)
        nn.init.normal_(self.table.weight, std=0.5)
        self.fc1 = nn.Linear(emb_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim, bias=False)

    def pool_tokens(self, batch_ids: List[torch.Tensor], batch_weights: List[torch.Tensor]) -> torch.Tensor:
        pooled = []
        for ids, w in zip(batch_ids, batch_weights):
            emb = self.table(ids)
            wn = w / (w.sum() + 1e-6)
            pooled.append((emb * wn.unsqueeze(1)).sum(dim=0))
        return torch.stack(pooled, dim=0)

    def forward_pooled(self, pooled: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        h = self.ln(F.silu(self.fc1(pooled)))
        z = self.fc2(h)
        return F.normalize(z, p=2, dim=-1) if normalize else z

    def forward_texts(self, texts: List[str], k0: int = 1, k1: int = 2, normalize: bool = True) -> torch.Tensor:
        b_ids, b_w = [], []
        for t in texts:
            ids, w = extract_char_ngrams(t, k0, k1, self.buckets)
            b_ids.append(torch.from_numpy(ids))
            b_w.append(torch.from_numpy(w))
        return self.forward_pooled(self.pool_tokens(b_ids, b_w), normalize=normalize)


class FrostEmbedQR(nn.Module):
    """QR Compositional ID embedding tables (m = 1024)."""

    def __init__(self, m: int = 1024, dim: int = 32):
        super().__init__()
        self.m = m
        self.w_q = nn.Embedding(m, dim)
        self.w_r = nn.Embedding(m, dim)
        nn.init.normal_(self.w_q.weight, mean=1.0, std=0.05)
        nn.init.normal_(self.w_r.weight, mean=1.0, std=0.05)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        q = (ids // self.m) % self.m
        r = ids % self.m
        return self.w_q(q) * self.w_r(r)


class FrostRetrieveTwoTower(nn.Module):
    """Asymmetric Two-Tower (Query: 144->96->64, Item: 128->96->64) with zero cross-features."""

    def __init__(self):
        super().__init__()
        self.q_net = nn.Sequential(nn.Linear(144, 96), nn.SiLU(), nn.Linear(96, 64))
        self.i_net = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 64))

    def encode_query(self, q_in: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.q_net(q_in), p=2, dim=-1)

    def encode_item(self, i_in: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.i_net(i_in), p=2, dim=-1)

    @staticmethod
    def corrected_logq_loss(q_vec: torch.Tensor, i_vec: torch.Tensor, log_q_prob: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
        logits = (q_vec @ i_vec.T) / temp
        logits = logits - log_q_prob.unsqueeze(0)
        labels = torch.arange(q_vec.size(0), device=q_vec.device)
        return F.cross_entropy(logits, labels)


class FrostRankMLP(nn.Module):
    """L1d-resident LTR Micro-MLP (32 -> 64 -> 32 -> 1, 4,225 params)."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return self.fc3(h).squeeze(-1)


def ips_lambdaloss(scores: torch.Tensor, rels: torch.Tensor, propensities: torch.Tensor, clip_max: float = 10.0) -> torch.Tensor:
    """IPS-weighted pairwise LambdaLoss for debiasing position-biased logs."""
    inv_prop = torch.clamp(1.0 / torch.clamp(propensities, min=1e-3), max=clip_max)
    diff_s = scores.unsqueeze(1) - scores.unsqueeze(0)
    diff_r = rels.unsqueeze(1) - rels.unsqueeze(0)
    mask = (diff_r > 0).float()
    pair_w = inv_prop.unsqueeze(1) * diff_r.clamp(min=0.0)
    loss = F.softplus(-diff_s) * mask * pair_w
    return loss.sum() / (mask.sum() + 1e-6)


class EWCRegularizer:
    """Empirical Fisher diagonal EWC regularizer with 0.8 decay."""

    def __init__(self, model: nn.Module, lambda_ewc: float = 50.0):
        self.lambda_ewc = lambda_ewc
        self.fisher: Dict[str, torch.Tensor] = {}
        self.star: Dict[str, torch.Tensor] = {}
        self.snapshot(model)

    def snapshot(self, model: nn.Module) -> None:
        self.star = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    def update_fisher(self, model: nn.Module, grads_sq: Dict[str, torch.Tensor]) -> None:
        max_val = max((float(g.max().item()) for g in grads_sq.values() if g.numel() > 0), default=1.0)
        max_val = max(max_val, 1e-8)
        for n, g in grads_sq.items():
            norm_g = g / max_val
            if n in self.fisher:
                self.fisher[n] = 0.8 * self.fisher[n] + 0.2 * norm_g
            else:
                self.fisher[n] = norm_g.clone()
        self.snapshot(model)

    def penalty(self, model: nn.Module) -> torch.Tensor:
        if not self.fisher:
            return torch.tensor(0.0)
        pen = torch.tensor(0.0)
        for n, p in model.named_parameters():
            if n in self.fisher and n in self.star:
                pen = pen + (self.fisher[n] * (p - self.star[n]).pow(2)).sum()
        return 0.5 * self.lambda_ewc * pen


def quantize_sym_int8(tensor: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 quantization for 64B-aligned FBM export."""
    arr = tensor.detach().cpu().numpy().astype(np.float32)
    if arr.ndim == 1:
        s = max(float(np.max(np.abs(arr))) / 127.0, 1e-8)
        q = np.clip(np.rint(arr / s), -127, 127).astype(np.int8)
        return q, np.array([s], dtype=np.float32)
    scales = np.maximum(np.max(np.abs(arr), axis=1) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(arr / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def export_frost_rank_fbm(model: FrostRankMLP, space_version_id: int, private_key_pem: Optional[bytes] = None) -> bytes:
    tensors = {}
    for name, param in model.named_parameters():
        if "weight" in name:
            q, sc = quantize_sym_int8(param)
            tensors[name] = (q, sc)
        else:
            tensors[name] = (param.detach().cpu().numpy().astype(np.float32), None)
    return encode_fbm_bundle(
        tensors=tensors,
        model_kind=4,
        space_version_id=space_version_id,
        private_key_pem=private_key_pem,
        flags=FLAG_INT8_SYM | FLAG_ALIGNED_64B,
    )
