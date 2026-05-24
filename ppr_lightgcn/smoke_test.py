"""
smoke_test.py
=============
Quick sanity check WITHOUT needing the MovieLens 1M download.
Builds a tiny synthetic implicit-feedback dataset and runs a few epochs of both
models to verify the pipeline is wired correctly.

Run:
    python smoke_test.py
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from data_loader import MovieLens1MDataset
from evaluator import dirichlet_energy, evaluate
from models import LightGCN, PPRLightGCN


def make_synthetic_ratings(path: str, n_users: int = 100, n_items: int = 80, seed: int = 0):
    """Create a fake ratings.dat in ML-1M format."""
    rng = np.random.RandomState(seed)
    rows = []
    for u in range(1, n_users + 1):
        # Each user "likes" ~20 random items with rating 4 or 5
        n_pos = rng.randint(15, 30)
        items = rng.choice(n_items, size=n_pos, replace=False) + 1
        for it in items:
            r = rng.choice([4, 5])
            ts = rng.randint(10**8, 10**9)
            rows.append(f"{u}::{it}::{r}::{ts}\n")
    with open(path, "w") as f:
        f.writelines(rows)


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ratings.dat")
        make_synthetic_ratings(path)

        ds = MovieLens1MDataset(
            ratings_path=path,
            rating_threshold=4.0,
            min_interactions=3,    # low for tiny dataset
            test_ratio=0.2,
            seed=0,
            device="cpu",
        )

        # --- LightGCN ---
        torch.manual_seed(0)
        m1 = LightGCN(ds.num_users, ds.num_items, embed_dim=16, n_layers=2, adj=ds.norm_adj)
        opt = torch.optim.Adam(m1.parameters(), lr=1e-2)
        for ep in range(20):
            users, pos, neg = ds.sample_bpr(64)
            loss, _, _ = m1.bpr_loss(users, pos, neg)
            opt.zero_grad(); loss.backward(); opt.step()
        r1, n1 = evaluate(m1, ds, k=10)
        d1 = dirichlet_energy(m1, ds)
        print(f"LightGCN (smoke):     Recall@10={r1:.4f}  NDCG@10={n1:.4f}  Dir={d1:.2f}")

        # --- PPR-LightGCN ---
        torch.manual_seed(0)
        m2 = PPRLightGCN(ds.num_users, ds.num_items, embed_dim=16, n_layers=2,
                         adj=ds.norm_adj, alpha=0.1)
        opt = torch.optim.Adam(m2.parameters(), lr=1e-2)
        for ep in range(20):
            users, pos, neg = ds.sample_bpr(64)
            loss, _, _ = m2.bpr_loss(users, pos, neg)
            opt.zero_grad(); loss.backward(); opt.step()
        r2, n2 = evaluate(m2, ds, k=10)
        d2 = dirichlet_energy(m2, ds)
        print(f"PPR-LightGCN (smoke): Recall@10={r2:.4f}  NDCG@10={n2:.4f}  Dir={d2:.2f}")

        # Test fixed-point inference
        E_star = m2.propagate_to_fixed_point()
        print(f"PPR fixed-point shape: {tuple(E_star.shape)}, norm={E_star.norm().item():.3f}")

        print("\n[OK] Both models trained, evaluated, and propagated end-to-end.")


if __name__ == "__main__":
    main()