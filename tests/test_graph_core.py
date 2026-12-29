import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_core.graph_core import BiasedMatrixFactorization2D, compute_ogl, sybil_rank


def test_sybilrank_and_ogl_sybil_attack():
    # Honest community of 12 users (0..11) + 50-bot Sybil ring (100..149) with 1 attack edge (100 <-> 11)
    adj = {u: [] for u in range(12)}
    for u in range(12):
        for v in range(u + 1, 12):
            if (u + v) % 2 == 0 or abs(u - v) == 1:
                adj[u].append(v)
                adj[v].append(u)
    for b in range(100, 150):
        adj[b] = [100 + ((b - 100 + d) % 50) for d in range(1, 11)] + [100 + ((b - 100 - d) % 50) for d in range(1, 11)]
    adj[100].append(11)
    adj[11].append(100)

    trust = sybil_rank(adj, honest_seeds=[0, 1, 2])
    assert trust[0] > 0.5
    assert max(trust[b] for b in range(100, 150)) < 0.20

    # 10 honest out-of-graph diverse users across 10 clusters vs 50-bot ring collapsed in 1 cluster
    clusters = {u: u for u in range(12)}
    for b in range(100, 150):
        clusters[b] = 999

    honest_gem = compute_ogl([(u, 0.9) for u in range(1, 11)], clusters, trust, author_1hop=set())
    sybil_ring = compute_ogl([(b, 0.9) for b in range(100, 150)], clusters, trust, author_1hop=set())
    assert honest_gem > sybil_ring * 2.0


def test_bridging_2d_bmf_2axis():
    # Synthesize 2-axis polarized graph: 4 camps, cross-axis consensus post 99 liked by all 4 camps
    ratings = []
    # Camp A (+1, 0), B (-1, 0), C (0, +1), D (0, -1)
    for u in range(0, 5):
        ratings += [(u, 1, 1.0), (u, 2, -1.0), (u, 99, 0.95)]
    for u in range(5, 10):
        ratings += [(u, 1, -1.0), (u, 2, 1.0), (u, 99, 0.95)]
    for u in range(10, 15):
        ratings += [(u, 3, 1.0), (u, 4, -1.0), (u, 99, 0.95)]
    for u in range(15, 20):
        ratings += [(u, 3, -1.0), (u, 4, 1.0), (u, 99, 0.95)]

    bmf = BiasedMatrixFactorization2D(epochs=120)
    bmf.fit(ratings)
    scores = bmf.bridge_scores()
    assert scores[99] > scores[1] and scores[99] > scores[3]
