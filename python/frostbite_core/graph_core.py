"""SybilRank Trust, Louvain-Clustered Out-of-Graph Lift (OGL), and 2D Bridging BMF."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import numpy as np


def sybil_rank(
    adj: Mapping[int, Sequence[int]],
    honest_seeds: Iterable[int],
    n_iter: int | None = None,
) -> Dict[int, float]:
    nodes = sorted(adj.keys())
    if not nodes:
        return {}
    n_nodes = len(nodes)
    idx_of = {u: i for i, u in enumerate(nodes)}
    deg = np.array([max(1, len(adj[u])) for u in nodes], dtype=np.float64)

    trust = np.zeros(n_nodes, dtype=np.float64)
    seeds = [idx_of[s] for s in honest_seeds if s in idx_of]
    if not seeds:
        return {u: 0.5 for u in nodes}
    for s in seeds:
        trust[s] = 1.0 / len(seeds)

    steps = n_iter if n_iter is not None else max(4, math.ceil(math.log2(max(n_nodes, 2))))
    for _ in range(steps):
        nxt = np.zeros(n_nodes, dtype=np.float64)
        for i, u in enumerate(nodes):
            t_share = trust[i] / deg[i]
            if t_share == 0.0:
                continue
            for v in adj[u]:
                j = idx_of.get(v)
                if j is not None:
                    nxt[j] += t_share
        trust = nxt

    normed = trust / deg
    seed_mean = float(np.mean([normed[s] for s in seeds]))
    scale = max(seed_mean, 1e-12)
    return {
        u: float(max(0.01, min(1.0, normed[idx_of[u]] / scale)))
        for u in nodes
    }


def compute_ogl(
    engagements: Sequence[Tuple[int, float]],
    user_cluster: Mapping[int, int],
    trust_weights: Mapping[int, float],
    author_1hop: Set[int],
    author_2hop: Set[int] | None = None,
) -> float:
    hop2 = author_2hop or set()
    cluster_sums: Dict[int, float] = defaultdict(float)
    for uid, w_s2 in engagements:
        if w_s2 <= 0.0:
            continue
        t_v = float(trust_weights.get(uid, 0.25))
        if uid in author_1hop:
            w_oog = 0.05
        elif uid in hop2:
            w_oog = 0.50
        else:
            w_oog = 1.00
        cid = int(user_cluster.get(uid, uid))
        cluster_sums[cid] += float(w_s2) * t_v * w_oog
    return float(sum(math.log1p(s_c) for s_c in cluster_sums.values()))


class BiasedMatrixFactorization2D:
    """Nightly 2D BMF (r_hat = mu + b_u + b_i + f_u . f_i) for multi-axis bridging."""

    def __init__(self, reg: float = 0.05, lr: float = 0.04, epochs: int = 80, seed: int = 7) -> None:
        self.reg = reg
        self.lr = lr
        self.epochs = epochs
        self.rng = np.random.default_rng(seed)
        self.mu = 0.0
        self.b_u: Dict[int, float] = {}
        self.b_i: Dict[int, float] = {}
        self.f_u: Dict[int, np.ndarray] = {}
        self.f_i: Dict[int, np.ndarray] = {}

    def fit(self, ratings: Sequence[Tuple[int, int, float]]) -> None:
        if not ratings:
            return
        users = sorted({u for u, _, _ in ratings})
        items = sorted({i for _, i, _ in ratings})
        self.mu = float(np.mean([r for _, _, r in ratings]))
        self.b_u = {u: 0.0 for u in users}
        self.b_i = {i: 0.0 for i in items}
        self.f_u = {u: self.rng.normal(0.0, 0.1, size=2) for u in users}
        self.f_i = {i: self.rng.normal(0.0, 0.1, size=2) for i in items}

        for _ in range(self.epochs):
            for u, i, r in ratings:
                pred = self.mu + self.b_u[u] + self.b_i[i] + float(np.dot(self.f_u[u], self.f_i[i]))
                err = r - pred
                self.b_u[u] += self.lr * (err - self.reg * self.b_u[u])
                self.b_i[i] += self.lr * (err - self.reg * self.b_i[i])
                fu = self.f_u[u].copy()
                fi = self.f_i[i].copy()
                self.f_u[u] += self.lr * (err * fi - self.reg * fu)
                self.f_i[i] += self.lr * (err * fu - self.reg * fi)

    def bridge_scores(self) -> Dict[int, float]:
        if not self.b_i:
            return {}
        vals = np.array(list(self.b_i.values()), dtype=np.float64)
        mean_b = float(np.mean(vals))
        std_b = max(float(np.std(vals)), 1e-6)
        out: Dict[int, float] = {}
        for item_id, b_val in self.b_i.items():
            b_z = (b_val - mean_b) / std_b
            pol = float(np.linalg.norm(self.f_i[item_id]))
            z = 2.0 * b_z - 1.5 * pol
            out[item_id] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        return out
