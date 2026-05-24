"""
sweep.py
========
Automated sweep over (K, alpha) to answer the report's experimental questions:

    Q1. Does PPR-LightGCN beat LightGCN at the same K?
    Q2. At K=1, does PPR-LightGCN still hold up?
    Q3. Which alpha is best?

Runs LightGCN(K) for each K in K_LIST, and PPR-LightGCN(K, alpha) for each
combination in K_LIST x ALPHA_LIST. Dumps a CSV summarising the results.

Usage:
    python sweep.py --data_path ./data/ml-1m/ratings.dat --epochs 100
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch

from data_loader import MovieLens1MDataset
from evaluator import dirichlet_energy, evaluate
from models import LightGCN, PPRLightGCN


K_LIST = [1, 2, 3, 4]
ALPHA_LIST = [0.05, 0.1, 0.15, 0.2, 0.3]


def train_quick(model, dataset, epochs, batch_size, lr, k, eval_every, early_stop_patience):
    """Compact training loop returning (best_recall, best_ndcg, final_dirichlet)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(dataset.train_pairs)
    n_batches = max(1, n_train // batch_size)
    best_recall, best_ndcg = 0.0, 0.0
    patience = 0
    final_dir = None
    for epoch in range(1, epochs + 1):
        model.train()
        for _ in range(n_batches):
            users, pos, neg = dataset.sample_bpr(batch_size)
            loss, _, _ = model.bpr_loss(users, pos, neg)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % eval_every == 0 or epoch == epochs:
            r, n = evaluate(model, dataset, k=k)
            if r > best_recall:
                best_recall, best_ndcg = r, n
                patience = 0
            else:
                patience += 1
            if patience >= early_stop_patience > 0:
                break
    final_dir = dirichlet_energy(model, dataset)
    return best_recall, best_ndcg, final_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=str, default="./data/ml-1m/ratings.dat")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--early_stop", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--embed_dim", type=int, default=64)
    p.add_argument("--l2_reg", type=float, default=1e-4)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_csv", type=str, default="sweep_results.csv")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[Sweep] device={args.device}, K_LIST={K_LIST}, ALPHA_LIST={ALPHA_LIST}")
    dataset = MovieLens1MDataset(
        ratings_path=args.data_path, seed=args.seed, device=args.device
    )

    rows = []
    header = ["model", "K", "alpha", "recall@k", "ndcg@k", "dirichlet", "time_s"]
    print("\n" + " | ".join(f"{h:>12s}" for h in header))

    # 1) LightGCN baselines for each K
    for K in K_LIST:
        torch.manual_seed(args.seed)
        model = LightGCN(
            dataset.num_users, dataset.num_items,
            embed_dim=args.embed_dim, n_layers=K,
            adj=dataset.norm_adj, l2_reg=args.l2_reg,
        ).to(args.device)
        t0 = time.time()
        r, n, d = train_quick(
            model, dataset,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            k=args.k, eval_every=args.eval_every, early_stop_patience=args.early_stop,
        )
        elapsed = time.time() - t0
        row = ["LightGCN", K, "-", f"{r:.4f}", f"{n:.4f}", f"{d:.2f}", f"{elapsed:.1f}"]
        rows.append(row)
        print(" | ".join(f"{str(x):>12s}" for x in row))

    # 2) PPR-LightGCN over (K, alpha)
    for K in K_LIST:
        for a in ALPHA_LIST:
            torch.manual_seed(args.seed)
            model = PPRLightGCN(
                dataset.num_users, dataset.num_items,
                embed_dim=args.embed_dim, n_layers=K,
                adj=dataset.norm_adj, alpha=a, l2_reg=args.l2_reg,
            ).to(args.device)
            t0 = time.time()
            r, n, d = train_quick(
                model, dataset,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                k=args.k, eval_every=args.eval_every, early_stop_patience=args.early_stop,
            )
            elapsed = time.time() - t0
            row = ["PPR-LightGCN", K, a, f"{r:.4f}", f"{n:.4f}", f"{d:.2f}", f"{elapsed:.1f}"]
            rows.append(row)
            print(" | ".join(f"{str(x):>12s}" for x in row))

    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\nSaved sweep results to {args.out_csv}")


if __name__ == "__main__":
    main()