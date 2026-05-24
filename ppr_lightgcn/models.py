"""
models.py
=========
Two models with identical training interface; only the propagation differs.

LightGCN (baseline):
    E^(k+1) = A_tilde E^(k)
    E_final = (1/(K+1)) * sum_{k=0..K} E^(k)
    => spectral filter  p_LGN(lambda) = (1/(K+1)) * sum_{k=0..K} lambda^k

PPR-LightGCN (proposed, eqn. (10) in the report):
    E^(k+1) = (1 - alpha) A_tilde E^(k) + alpha E^(0)
    E_final = E^(K)
    => spectral filter (degree-K polynomial)
       g_K(lambda) = alpha * sum_{k=0..K-1} (1-alpha)^k lambda^k + (1-alpha)^K lambda^K
    => limit K -> infinity:
       p_PPR(lambda) = alpha / (1 - (1 - alpha) lambda)

Both train with BPR loss; L2 regularisation is applied ONLY on the initial
embeddings of the batch's (u, i_pos, i_neg) entries (matches LightGCN paper).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _BaseGCN(nn.Module):
    """Shared embedding storage and BPR scoring; subclasses define propagate()."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embed_dim: int,
        adj: torch.Tensor,
        l2_reg: float = 1e-4,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        self.adj = adj  # (M+N) x (M+N) sparse, coalesced
        self.l2_reg = l2_reg

        # E^(0): the only trainable parameters
        self.embedding = nn.Embedding(num_users + num_items, embed_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

    def propagate(self) -> torch.Tensor:
        raise NotImplementedError

    def bpr_loss(
        self,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
    ):
        """
        Standard BPR loss + L2 on initial embeddings of the touched rows.
        Returns (total_loss, bpr_term, l2_term) where total = bpr + l2_reg * l2_term.
        """
        E = self.propagate()
        u_e = E[users]
        pos_e = E[self.num_users + pos_items]
        neg_e = E[self.num_users + neg_items]

        pos_scores = (u_e * pos_e).sum(dim=1)
        neg_scores = (u_e * neg_e).sum(dim=1)

        bpr = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()

        # L2 on E^(0) entries actually used in this batch
        E0 = self.embedding.weight
        l2 = (
            E0[users].pow(2).sum()
            + E0[self.num_users + pos_items].pow(2).sum()
            + E0[self.num_users + neg_items].pow(2).sum()
        ) / users.shape[0]

        return bpr + self.l2_reg * l2, bpr.detach(), l2.detach()


class LightGCN(_BaseGCN):
    """LightGCN (He et al., SIGIR 2020)."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embed_dim: int,
        n_layers: int,
        adj: torch.Tensor,
        l2_reg: float = 1e-4,
    ):
        super().__init__(num_users, num_items, embed_dim, adj, l2_reg)
        self.n_layers = n_layers

    def propagate(self) -> torch.Tensor:
        E = self.embedding.weight
        all_embs = [E]
        for _ in range(self.n_layers):
            E = torch.sparse.mm(self.adj, E)
            all_embs.append(E)
        return torch.stack(all_embs, dim=0).mean(dim=0)


class PPRLightGCN(_BaseGCN):
    """
    PPR-LightGCN (proposed).
    Eqn. (10):  E^(k+1) = (1 - alpha) A_tilde E^(k) + alpha E^(0).
    Final embedding is taken as E^(K) (no extra mean — geometric layer-weights
    alpha*(1-alpha)^k are baked into the propagation; see Corollary 4.2).
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embed_dim: int,
        n_layers: int,
        adj: torch.Tensor,
        alpha: float = 0.1,
        l2_reg: float = 1e-4,
        learnable_alpha: bool = False,
    ):
        super().__init__(num_users, num_items, embed_dim, adj, l2_reg)
        self.n_layers = n_layers
        if learnable_alpha:
            # alpha = sigmoid(theta) in (0,1); see report §7.1.
            # Initialise theta so that sigmoid(theta) == alpha.
            import math
            theta_init = math.log(alpha / (1.0 - alpha))
            self._theta = nn.Parameter(torch.tensor(theta_init, dtype=torch.float32))
            self.learnable_alpha = True
        else:
            self.register_buffer("_alpha_buf", torch.tensor(alpha, dtype=torch.float32))
            self.learnable_alpha = False

    @property
    def alpha(self) -> torch.Tensor:
        if self.learnable_alpha:
            return torch.sigmoid(self._theta)
        return self._alpha_buf

    def propagate(self) -> torch.Tensor:
        E0 = self.embedding.weight
        a = self.alpha
        E = E0
        for _ in range(self.n_layers):
            E = (1.0 - a) * torch.sparse.mm(self.adj, E) + a * E0
        return E

    @torch.no_grad()
    def propagate_to_fixed_point(self, eps: float = 1e-5, max_iter: int = 200):
        """
        Offline inference at the fixed point E* = alpha (I - (1-alpha) A_tilde)^{-1} E^(0).
        Computed iteratively. See Algorithm 2 / Theorem 5.1 in the report.
        """
        E0 = self.embedding.weight
        a = float(self.alpha.item()) if isinstance(self.alpha, torch.Tensor) else float(self.alpha)
        E = E0.clone()
        for _ in range(max_iter):
            E_new = (1.0 - a) * torch.sparse.mm(self.adj, E) + a * E0
            delta = (E_new - E).norm().item()
            E = E_new
            if delta < eps:
                break
        return E