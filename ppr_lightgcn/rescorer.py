"""
rescorer.py
===========
Re-score checkpoints với Recall@10, NDCG@10, MRR@10.

Sử dụng để:
1. Load checkpoint đã lưu từ Phase 3/4
2. Tính lại metrics ở K=10 (hoặc K tùy ý)
3. So sánh với K=20 cũ, visualize kết quả
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from evaluator import dirichlet_energy
from models import PPRLightGCN, LightGCN
from data_loader import MovieLens1MDataset


@torch.no_grad()
def evaluate_with_mrr(
    model,
    dataset,
    k: int = 10,
    batch_size: int = 1024,
) -> Tuple[float, float, float]:
    """
    Return (Recall@k, NDCG@k, MRR@k) cho test set.
    
    MRR = Mean Reciprocal Rank (trung bình 1/rank của first hit)
    """
    model.eval()
    device = dataset.norm_adj.device

    E = model.propagate()
    user_emb = E[: dataset.num_users]
    item_emb = E[dataset.num_users :]

    test_users = [u for u, s in dataset.test_user_items.items() if len(s) > 0]
    if not test_users:
        return 0.0, 0.0, 0.0

    # IDCG(n) = sum_{i=0}^{min(k,n)-1} 1/log2(i+2)
    idcg_each = np.array([1.0 / math.log2(i + 2) for i in range(k)])
    idcg_cum = np.cumsum(idcg_each)

    recalls, ndcgs, mrrs = [], [], []

    for start in range(0, len(test_users), batch_size):
        batch = test_users[start : start + batch_size]
        u_t = torch.LongTensor(batch).to(device)
        scores = user_emb[u_t] @ item_emb.T  # (B, N)

        # Mask training items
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

            # Recall@K
            recall = float(hits.sum()) / n_true
            recalls.append(recall)

            # NDCG@K
            dcg = float((hits / np.log2(np.arange(k) + 2)).sum())
            ideal_n = min(k, n_true)
            idcg = float(idcg_cum[ideal_n - 1]) if ideal_n > 0 else 1.0
            ndcg = dcg / idcg if idcg > 0 else 0.0
            ndcgs.append(ndcg)

            # MRR@K
            first_hit_pos = np.where(hits > 0)[0]
            mrr = 1.0 / (first_hit_pos[0] + 1) if len(first_hit_pos) > 0 else 0.0
            mrrs.append(mrr)

    return (
        float(np.mean(recalls)),
        float(np.mean(ndcgs)),
        float(np.mean(mrrs)),
    )


def load_checkpoint_for_rescore(
    checkpoint_path: str,
    dataset: MovieLens1MDataset,
    device: str = "cuda",
) -> Tuple[torch.nn.Module, Dict]:
    """
    Load model từ checkpoint. 
    
    Returns (model, metadata_dict)
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    metadata = ckpt.get("metadata", {})
    
    # Determine model type
    model_type = metadata.get("model_type", "PPR-LightGCN")
    
    # Build model
    if model_type == "PPR-LightGCN":
        model = PPRLightGCN(
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            embed_dim=metadata.get("embed_dim", 64),
            n_layers=metadata.get("n_layers", 3),
            adj=dataset.norm_adj,
            alpha=metadata.get("alpha", 0.1),
            l2_reg=metadata.get("l2_reg", 1e-4),
            learnable_alpha=metadata.get("learnable_alpha", False),
        )
    else:  # LightGCN
        model = LightGCN(
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            embed_dim=metadata.get("embed_dim", 64),
            n_layers=metadata.get("n_layers", 3),
            adj=dataset.norm_adj,
            l2_reg=metadata.get("l2_reg", 1e-4),
        )
    
    model = model.to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    
    return model, metadata


def rescore_checkpoint(
    checkpoint_path: str,
    dataset: MovieLensDataset,
    k_list: List[int] = [10, 20],
    device: str = "cuda",
) -> Dict:
    """
    Re-score một checkpoint với multiple K values.
    
    Args:
        checkpoint_path: Đường dẫn tới checkpoint (.pt)
        dataset: MovieLensDataset object
        k_list: List of K values to evaluate (default: [10, 20])
        device: "cuda" hoặc "cpu"
    
    Returns:
        Dict với structure:
        {
            "checkpoint": str,
            "metadata": {...},
            "metrics": {
                "10": {"recall": ..., "ndcg": ..., "mrr": ...},
                "20": {"recall": ..., "ndcg": ..., "mrr": ...},
            }
        }
    """
    model, metadata = load_checkpoint_for_rescore(checkpoint_path, dataset, device)
    
    results = {
        "checkpoint": str(checkpoint_path),
        "metadata": metadata,
        "metrics": {},
    }
    
    for k in k_list:
        recall, ndcg, mrr = evaluate_with_mrr(model, dataset, k=k)
        results["metrics"][str(k)] = {
            "recall": recall,
            "ndcg": ndcg,
            "mrr": mrr,
        }
    
    # Optional: Dirichlet energy
    try:
        dir_e = dirichlet_energy(model, dataset)
        results["dirichlet_energy"] = dir_e
    except:
        pass
    
    return results


def rescore_batch(
    checkpoint_dir: str,
    dataset: MovieLensDataset,
    k_list: List[int] = [10, 20],
    device: str = "cuda",
    pattern: str = "*.pt",
) -> List[Dict]:
    """
    Re-score toàn bộ checkpoints trong một directory.
    
    Args:
        checkpoint_dir: Thư mục chứa checkpoints
        dataset: MovieLensDataset
        k_list: List of K to evaluate
        device: "cuda" hoặc "cpu"
        pattern: Glob pattern (default "*.pt")
    
    Returns:
        List of rescore results
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoints = sorted(checkpoint_dir.glob(pattern))
    
    if not checkpoints:
        print(f"No checkpoints matching pattern '{pattern}' in {checkpoint_dir}")
        return []
    
    all_results = []
    for i, ckpt_path in enumerate(checkpoints, 1):
        print(f"[{i}/{len(checkpoints)}] Rescoring {ckpt_path.name}...")
        try:
            result = rescore_checkpoint(
                str(ckpt_path), dataset, k_list=k_list, device=device
            )
            all_results.append(result)
            print(f"  ✓ K10: R={result['metrics']['10']['recall']:.4f} "
                  f"N={result['metrics']['10']['ndcg']:.4f} "
                  f"MRR={result['metrics']['10']['mrr']:.4f}")
        except Exception as e:
            print(f"  ✗ Error: {e}")
    
    return all_results


def print_rescore_summary(rescore_results: Dict, k: int = 10):
    """Pretty-print rescore results."""
    metadata = rescore_results.get("metadata", {})
    metrics = rescore_results.get("metrics", {}).get(str(k), {})
    
    print(f"\n{'=' * 70}")
    print(f"Checkpoint: {rescore_results['checkpoint']}")
    print(f"{'=' * 70}")
    print(f"Model:   {metadata.get('model_type', 'Unknown')}")
    print(f"K={metadata.get('n_layers')}, α={metadata.get('alpha', 'N/A')}")
    print(f"Epoch:   {metadata.get('epoch', 'N/A')}")
    print(f"\nMetrics @ K={k}:")
    print(f"  Recall@{k}: {metrics.get('recall', 0):.4f}")
    print(f"  NDCG@{k}:   {metrics.get('ndcg', 0):.4f}")
    print(f"  MRR@{k}:    {metrics.get('mrr', 0):.4f}")
    
    if "dirichlet_energy" in rescore_results:
        print(f"  Dirichlet Energy: {rescore_results['dirichlet_energy']:.4f}")
    print()


def compare_rescores(
    rescore_results_list: List[Dict],
    k_eval: int = 10,
    sort_by: str = "ndcg",
) -> None:
    """
    Print bảng so sánh nhiều rescores.
    
    Args:
        rescore_results_list: List of rescore dicts
        k_eval: K value to display
        sort_by: "recall", "ndcg", hoặc "mrr"
    """
    if not rescore_results_list:
        print("No results to compare")
        return
    
    # Build table data
    rows = []
    for res in rescore_results_list:
        meta = res.get("metadata", {})
        metrics = res.get("metrics", {}).get(str(k_eval), {})
        
        rows.append({
            "config": f"K={meta.get('n_layers')}, α={meta.get('alpha')}",
            "epoch": meta.get("epoch", "?"),
            "recall": metrics.get("recall", 0),
            "ndcg": metrics.get("ndcg", 0),
            "mrr": metrics.get("mrr", 0),
            "path": Path(res["checkpoint"]).name,
        })
    
    # Sort
    sort_key = {"recall": lambda x: x["recall"], 
                "ndcg": lambda x: x["ndcg"],
                "mrr": lambda x: x["mrr"]}.get(sort_by, lambda x: x["ndcg"])
    rows.sort(key=sort_key, reverse=True)
    
    # Print table
    print(f"\n{'=' * 100}")
    print(f"Rescores Comparison (K={k_eval}, sorted by {sort_by.upper()})")
    print(f"{'=' * 100}")
    print(f"{'Config':<18} {'Epoch':<8} {'Recall@'+str(k_eval):<12} {'NDCG@'+str(k_eval):<12} {'MRR@'+str(k_eval):<12} {'Checkpoint':<30}")
    print(f"{'-' * 100}")
    
    for row in rows:
        print(f"{row['config']:<18} {row['epoch']:<8} "
              f"{row['recall']:<12.4f} {row['ndcg']:<12.4f} {row['mrr']:<12.4f} "
              f"{row['path']:<30}")
    print()
