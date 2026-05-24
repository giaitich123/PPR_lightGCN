"""
evaluator.py
============
Full-ranking evaluation: for each test user, score all items, mask items seen
in training, take top-K, and compute Recall@K and NDCG@K.

Also includes Dirichlet energy  Dir(E) = tr(E^T L E)  with L = I - A_tilde,
used in §5.2 of the report to quantify over-smoothing (research question Q4).
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch


@torch.no_grad()
def evaluate(
    model,
    dataset,
    k: int = 20,
    batch_size: int = 1024,
) -> Tuple[float, float]:
    """Return (Recall@k, NDCG@k) averaged over test users with >=1 test item."""
    model.eval()
    device = dataset.norm_adj.device

    E = model.propagate()
    user_emb = E[: dataset.num_users]
    item_emb = E[dataset.num_users :]

    test_users = [u for u, s in dataset.test_user_items.items() if len(s) > 0]
    if not test_users:
        return 0.0, 0.0

    # IDCG(n) = sum_{i=0}^{min(k,n)-1} 1/log2(i+2)
    idcg_each = np.array([1.0 / math.log2(i + 2) for i in range(k)])
    idcg_cum = np.cumsum(idcg_each)

    recalls, ndcgs = [], []

    for start in range(0, len(test_users), batch_size):
        batch = test_users[start : start + batch_size]
        u_t = torch.LongTensor(batch).to(device)
        scores = user_emb[u_t] @ item_emb.T  # (B, N)

        # Mask training items with very negative score
        for bi, u in enumerate(batch):
            train_items = dataset.train_user_items.get(u)
            if train_items:
                idx = torch.LongTensor(list(train_items)).to(device)
                scores[bi].index_fill_(0, idx, float("-inf"))

        _, topk_idx = scores.topk(k, dim=1)  # (B, k)
        topk_idx = topk_idx.cpu().numpy()

        for bi, u in enumerate(batch):
            true_set = dataset.test_user_items[u]
            n_true = len(true_set)
            hits = np.fromiter(
                (1.0 if it in true_set else 0.0 for it in topk_idx[bi]),
                dtype=np.float32,
                count=k,
            )
            recall = float(hits.sum()) / n_true
            dcg = float((hits / np.log2(np.arange(k) + 2)).sum())
            ideal_n = min(k, n_true)
            idcg = float(idcg_cum[ideal_n - 1]) if ideal_n > 0 else 1.0
            ndcg = dcg / idcg if idcg > 0 else 0.0
            recalls.append(recall)
            ndcgs.append(ndcg)

    return float(np.mean(recalls)), float(np.mean(ndcgs))


@torch.no_grad()
def dirichlet_energy(model, dataset) -> float:
    """
    Dir(E) = tr(E^T L E),  L = I - A_tilde.
    Low value -> embeddings have collapsed onto smooth subspace (over-smoothing).
    Equivalent form used here for efficiency:
        Dir(E) = ||E||_F^2 - tr(E^T A_tilde E)
    """
    model.eval()
    E = model.propagate()
    AE = torch.sparse.mm(dataset.norm_adj, E)
    quad = (E * AE).sum().item()       # tr(E^T A_tilde E)
    frob_sq = E.pow(2).sum().item()    # tr(E^T E)
    return frob_sq - quad