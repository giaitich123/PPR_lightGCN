"""
data_loader.py
==============
MovieLens 1M -> implicit-feedback bipartite graph for LightGCN-style training.

Workflow
--------
1) Load ratings.dat (UserID::MovieID::Rating::Timestamp).
2) Convert to implicit feedback by keeping ratings >= `rating_threshold`.
3) K-core filter (iteratively drop users/items with < `min_interactions`).
4) Re-index to contiguous 0..M-1 / 0..N-1.
5) Per-user random train/test split.
6) Build symmetric normalized adjacency
       A_tilde = D^{-1/2} A D^{-1/2},  A = [[0, R], [R^T, 0]]
   as a coalesced torch.sparse_coo_tensor of shape (M+N, M+N).
7) Provide a BPR mini-batch sampler.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


class MovieLens1MDataset:
    def __init__(
        self,
        ratings_path: str,
        rating_threshold: float = 4.0,
        min_interactions: int = 10,
        test_ratio: float = 0.2,
        seed: int = 42,
        device: str = "cpu",
    ):
        assert os.path.exists(ratings_path), f"Not found: {ratings_path}"
        self.device = device
        self._rng = np.random.RandomState(seed)

        # 1) Load
        df = self._load_ratings(ratings_path)

        # 2) Implicit feedback: keep "liked" ratings only
        df = df[df["rating"] >= rating_threshold].reset_index(drop=True)

        # 3) K-core filter
        df = self._k_core_filter(df, min_interactions)
        assert len(df) > 0, "Empty after k-core filter; lower min_interactions."

        # 4) Re-index to contiguous IDs
        users_sorted = sorted(df["user"].unique())
        items_sorted = sorted(df["item"].unique())
        self.user2id = {u: i for i, u in enumerate(users_sorted)}
        self.item2id = {it: i for i, it in enumerate(items_sorted)}
        df["u"] = df["user"].map(self.user2id)
        df["i"] = df["item"].map(self.item2id)
        self.num_users = len(self.user2id)
        self.num_items = len(self.item2id)

        # 5) Per-user random train/test split
        self.train_df, self.test_df = self._split_per_user(df, test_ratio)

        # 6) Build dicts: user_id -> set(item_ids)
        self.train_user_items: dict[int, set[int]] = defaultdict(set)
        self.test_user_items: dict[int, set[int]] = defaultdict(set)
        for u, i in zip(self.train_df["u"].values, self.train_df["i"].values):
            self.train_user_items[u].add(int(i))
        for u, i in zip(self.test_df["u"].values, self.test_df["i"].values):
            self.test_user_items[u].add(int(i))

        # Numpy array of training (u, i) pairs for fast BPR sampling
        self.train_pairs: np.ndarray = np.stack(
            [self.train_df["u"].values, self.train_df["i"].values], axis=1
        ).astype(np.int64)

        # Pre-build a CSR mask of train interactions for vectorised neg sampling
        self._train_csr = sp.csr_matrix(
            (
                np.ones(len(self.train_pairs), dtype=np.bool_),
                (self.train_pairs[:, 0], self.train_pairs[:, 1]),
            ),
            shape=(self.num_users, self.num_items),
            dtype=bool,
        )

        # 7) Build normalized adjacency (torch sparse, coalesced)
        self.norm_adj: torch.Tensor = self._build_norm_adj()

        # Summary
        n_train = len(self.train_pairs)
        n_test = len(self.test_df)
        density = n_train / (self.num_users * self.num_items)
        print("[Dataset] MovieLens 1M")
        print(f"  users          = {self.num_users}")
        print(f"  items          = {self.num_items}")
        print(f"  train pairs    = {n_train}")
        print(f"  test pairs     = {n_test}")
        print(f"  density        = {density:.4%}")

    # ---------- private helpers ----------

    @staticmethod
    def _load_ratings(path: str) -> pd.DataFrame:
        return pd.read_csv(
            path,
            sep="::",
            engine="python",
            names=["user", "item", "rating", "timestamp"],
            encoding="latin-1",
        )

    @staticmethod
    def _k_core_filter(df: pd.DataFrame, k: int) -> pd.DataFrame:
        """Iterative k-core: alternately drop users with <k items and items with <k users."""
        while True:
            uc = df.groupby("user").size()
            ic = df.groupby("item").size()
            keep_u = uc[uc >= k].index
            keep_i = ic[ic >= k].index
            new_df = df[df["user"].isin(keep_u) & df["item"].isin(keep_i)]
            if len(new_df) == len(df):
                return new_df.reset_index(drop=True)
            df = new_df

    def _split_per_user(
        self, df: pd.DataFrame, test_ratio: float
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Random split per user; guarantee each user has >=1 train and >=1 test item."""
        train_idx, test_idx = [], []
        for _, group in df.groupby("u"):
            idx = group.index.values.copy()
            self._rng.shuffle(idx)
            n_total = len(idx)
            n_test = max(1, int(round(n_total * test_ratio)))
            if n_test >= n_total:
                n_test = n_total - 1
            test_idx.extend(idx[:n_test])
            train_idx.extend(idx[n_test:])
        return (
            df.loc[train_idx].reset_index(drop=True),
            df.loc[test_idx].reset_index(drop=True),
        )

    def _build_norm_adj(self) -> torch.Tensor:
        """Symmetric normalized bipartite adjacency as a torch sparse_coo_tensor."""
        M, N = self.num_users, self.num_items
        u_arr = self.train_pairs[:, 0]
        i_arr = self.train_pairs[:, 1]

        R = sp.coo_matrix(
            (np.ones(len(u_arr), dtype=np.float32), (u_arr, i_arr)),
            shape=(M, N),
        )

        # A = [[0, R], [R^T, 0]]
        zero_uu = sp.csr_matrix((M, M), dtype=np.float32)
        zero_ii = sp.csr_matrix((N, N), dtype=np.float32)
        upper = sp.hstack([zero_uu, R])
        lower = sp.hstack([R.transpose(), zero_ii])
        A = sp.vstack([upper, lower]).tocsr()

        # Symmetric normalization
        deg = np.array(A.sum(axis=1)).flatten()
        with np.errstate(divide="ignore"):
            deg_inv_sqrt = np.power(deg, -0.5)
        deg_inv_sqrt[~np.isfinite(deg_inv_sqrt)] = 0.0
        D_inv_sqrt = sp.diags(deg_inv_sqrt)
        norm_adj = (D_inv_sqrt @ A @ D_inv_sqrt).tocoo()

        indices = torch.LongTensor(np.stack([norm_adj.row, norm_adj.col]))
        values = torch.FloatTensor(norm_adj.data)
        shape = torch.Size(norm_adj.shape)
        return (
            torch.sparse_coo_tensor(indices, values, shape).coalesce().to(self.device)
        )

    # ---------- public API ----------

    def sample_bpr(
        self, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample (u, i_pos, i_neg) triplets.
        - (u, i_pos) is drawn uniformly from training pairs.
        - i_neg is drawn uniformly from items, rejected if it appears in u's train set.
        Returns three LongTensors of shape (batch_size,) on self.device.
        """
        n = len(self.train_pairs)
        idx = self._rng.randint(0, n, size=batch_size)
        users = self.train_pairs[idx, 0]
        pos = self.train_pairs[idx, 1]

        # Initial proposal
        neg = self._rng.randint(0, self.num_items, size=batch_size).astype(np.int64)

        # Vectorised rejection: query the CSR mask in one pass; resample collisions
        mask = self._train_csr  # boolean (M, N) CSR
        for _ in range(10):  # at most 10 rejection rounds — almost always 1–2 suffice
            collisions = np.asarray(mask[users, neg]).flatten()
            if not collisions.any():
                break
            n_bad = int(collisions.sum())
            neg[collisions] = self._rng.randint(0, self.num_items, size=n_bad)
        # Final safety fallback: per-user loop (extremely rare on ML-1M)
        if np.asarray(mask[users, neg]).flatten().any():
            for k in range(batch_size):
                while neg[k] in self.train_user_items[users[k]]:
                    neg[k] = self._rng.randint(0, self.num_items)

        return (
            torch.from_numpy(users.astype(np.int64)).to(self.device),
            torch.from_numpy(pos.astype(np.int64)).to(self.device),
            torch.from_numpy(neg.astype(np.int64)).to(self.device),
        )