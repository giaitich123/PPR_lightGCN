"""
train.py
========
Train LightGCN and/or PPR-LightGCN on MovieLens 1M.

Examples
--------
# Compare both models with default hyperparameters (K=3, alpha=0.1)
python train.py --data_path ./data/ml-1m/ratings.dat

# Only PPR with K=2
python train.py --model ppr --n_layers 2 --alpha 0.1

# Address Q2 — does PPR keep quality at K=1?
python train.py --n_layers 1 --alpha 0.15
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.optim as optim

from data_loader import MovieLens1MDataset
from evaluator import dirichlet_energy, evaluate
from models import LightGCN, PPRLightGCN


def train_one(
    model: torch.nn.Module,
    dataset: MovieLens1MDataset,
    args,
    name: str = "Model",
) -> Tuple[float, float, List[Dict]]:
    """Train `model` end-to-end; return (best_recall, best_ndcg, history)."""
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    n_train = len(dataset.train_pairs)
    n_batches = max(1, n_train // args.batch_size)

    best_recall, best_ndcg, best_epoch = 0.0, 0.0, 0
    history: List[Dict] = []
    patience_counter = 0

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n========== Training {name} ==========")
    print(f"  trainable params = {n_params:,}")
    print(f"  batches/epoch    = {n_batches}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss, total_bpr = 0.0, 0.0

        for _ in range(n_batches):
            users, pos, neg = dataset.sample_bpr(args.batch_size)
            loss, bpr, _ = model.bpr_loss(users, pos, neg)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_bpr += bpr.item()

        train_time = time.time() - t0
        avg_loss = total_loss / n_batches
        avg_bpr = total_bpr / n_batches

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            t0 = time.time()
            recall, ndcg = evaluate(model, dataset, k=args.k)
            eval_time = time.time() - t0
            dir_e = dirichlet_energy(model, dataset) if args.log_dirichlet else None

            entry = {
                "epoch": epoch,
                "loss": avg_loss,
                "bpr": avg_bpr,
                "recall": recall,
                "ndcg": ndcg,
                "dirichlet": dir_e,
            }
            history.append(entry)

            star = ""
            if recall > best_recall:
                best_recall, best_ndcg, best_epoch = recall, ndcg, epoch
                star = " *"
                patience_counter = 0
            else:
                patience_counter += 1

            extra = f" | Dir={dir_e:.2f}" if dir_e is not None else ""
            print(
                f"[{name}] ep {epoch:3d} | loss={avg_loss:.4f} bpr={avg_bpr:.4f} "
                f"| R@{args.k}={recall:.4f} N@{args.k}={ndcg:.4f}{extra} "
                f"| {train_time:.1f}s + {eval_time:.1f}s{star}"
            )

            if args.early_stop > 0 and patience_counter >= args.early_stop:
                print(f"[{name}] early stop at epoch {epoch} (no improvement for {args.early_stop} evals)")
                break

    print(f"[{name}] BEST  @ epoch {best_epoch}:  Recall@{args.k}={best_recall:.4f}  NDCG@{args.k}={best_ndcg:.4f}")
    return best_recall, best_ndcg, history


def main():
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--data_path", type=str, default="./data/ml-1m/ratings.dat")
    p.add_argument("--rating_threshold", type=float, default=4.0)
    p.add_argument("--min_interactions", type=int, default=10)
    p.add_argument("--test_ratio", type=float, default=0.2)
    # Model
    p.add_argument("--embed_dim", type=int, default=64)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--alpha", type=float, default=0.1, help="PPR teleport coefficient")
    p.add_argument("--learnable_alpha", action="store_true")
    p.add_argument("--l2_reg", type=float, default=1e-4)
    # Optim
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--early_stop", type=int, default=10, help="early-stop patience (in evals); 0 disables")
    p.add_argument("--k", type=int, default=20, help="top-K for evaluation")
    # Misc
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model", type=str, default="both", choices=["lightgcn", "ppr", "both"])
    p.add_argument("--log_dirichlet", action="store_true", help="log Dirichlet energy at each eval")
    p.add_argument("--save_json", type=str, default=None, help="if set, write final metrics + history to this path")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[Setup] device = {args.device}")
    dataset = MovieLens1MDataset(
        ratings_path=args.data_path,
        rating_threshold=args.rating_threshold,
        min_interactions=args.min_interactions,
        test_ratio=args.test_ratio,
        seed=args.seed,
        device=args.device,
    )

    results: Dict[str, Dict] = {}

    if args.model in ("lightgcn", "both"):
        torch.manual_seed(args.seed)  # identical init across models
        model_lgn = LightGCN(
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            embed_dim=args.embed_dim,
            n_layers=args.n_layers,
            adj=dataset.norm_adj,
            l2_reg=args.l2_reg,
        ).to(args.device)
        r, n, hist = train_one(model_lgn, dataset, args, name=f"LightGCN(K={args.n_layers})")
        results["LightGCN"] = {"recall": r, "ndcg": n, "history": hist}

    if args.model in ("ppr", "both"):
        torch.manual_seed(args.seed)
        model_ppr = PPRLightGCN(
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            embed_dim=args.embed_dim,
            n_layers=args.n_layers,
            adj=dataset.norm_adj,
            alpha=args.alpha,
            l2_reg=args.l2_reg,
            learnable_alpha=args.learnable_alpha,
        ).to(args.device)
        tag = f"PPR-LightGCN(K={args.n_layers}, α={args.alpha}{'-learn' if args.learnable_alpha else ''})"
        r, n, hist = train_one(model_ppr, dataset, args, name=tag)
        results["PPR-LightGCN"] = {"recall": r, "ndcg": n, "history": hist}

    # ----- Summary -----
    print("\n========== Summary ==========")
    print(f"{'Model':28s}  {'Recall@'+str(args.k):>10s}  {'NDCG@'+str(args.k):>10s}")
    for name, m in results.items():
        print(f"{name:28s}  {m['recall']:10.4f}  {m['ndcg']:10.4f}")
    if "LightGCN" in results and "PPR-LightGCN" in results:
        base = results["LightGCN"]
        prop = results["PPR-LightGCN"]
        if base["recall"] > 0 and base["ndcg"] > 0:
            d_r = (prop["recall"] - base["recall"]) / base["recall"] * 100
            d_n = (prop["ndcg"] - base["ndcg"]) / base["ndcg"] * 100
            print(f"\nImprovement of PPR-LightGCN over LightGCN:")
            print(f"  Recall@{args.k}: {d_r:+.2f}%")
            print(f"  NDCG@{args.k}:   {d_n:+.2f}%")

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=2)
        print(f"\nSaved metrics to {args.save_json}")


if __name__ == "__main__":
    main()