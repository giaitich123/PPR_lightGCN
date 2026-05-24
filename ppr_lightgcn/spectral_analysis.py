"""
spectral_analysis.py
====================
Standalone analytical script (no training).  Plots the spectral response
   p_LGN(lambda)  vs.  g_K(lambda)  vs.  p_PPR(lambda)
for the filters discussed in §3.1, §4.3, and Table 1 of the report.

Run:
    python spectral_analysis.py
Produces:
    spectral_response.png
"""

from __future__ import annotations

import numpy as np


def p_lgn(lam: np.ndarray, K: int) -> np.ndarray:
    """LightGCN polynomial filter: (1/(K+1)) sum_{k=0..K} lambda^k."""
    out = np.zeros_like(lam, dtype=float)
    for k in range(K + 1):
        out += lam ** k
    return out / (K + 1)


def g_K(lam: np.ndarray, K: int, alpha: float) -> np.ndarray:
    """
    Finite-K PPR filter (eqn. (11)):
       g_K(lambda) = alpha sum_{k=0..K-1} (1-alpha)^k lambda^k + (1-alpha)^K lambda^K
    """
    out = np.zeros_like(lam, dtype=float)
    for k in range(K):
        out += alpha * ((1 - alpha) ** k) * (lam ** k)
    out += ((1 - alpha) ** K) * (lam ** K)
    return out


def p_ppr(lam: np.ndarray, alpha: float) -> np.ndarray:
    """Limit filter (eqn. (13)):  alpha / (1 - (1-alpha) lambda)."""
    return alpha / (1.0 - (1.0 - alpha) * lam)


def print_table(K: int = 3, alpha: float = 0.1) -> None:
    """Reproduce Table 1 from the report."""
    pts = np.array([1.0, 0.5, 0.0, -1.0])
    print(f"\nTable 1 reproduction (K={K}, alpha={alpha})")
    print(f"{'lambda':>10s} {'p_LGN':>10s} {'g_K':>10s} {'p_PPR':>10s}")
    for lam in pts:
        v = np.array([lam])
        print(f"{lam:>10.2f} {p_lgn(v, K)[0]:>10.4f} {g_K(v, K, alpha)[0]:>10.4f} {p_ppr(v, alpha)[0]:>10.4f}")


def make_plot(out_path: str = "spectral_response.png") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot.")
        return

    lam = np.linspace(-1.0, 1.0, 400)
    K = 3

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: LightGCN at different K
    ax = axes[0]
    for K_ in [1, 2, 3, 4]:
        ax.plot(lam, p_lgn(lam, K_), label=f"LightGCN K={K_}")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_xlabel(r"$\lambda$  (eigenvalue of $\tilde{A}$)")
    ax.set_ylabel(r"filter response $p(\lambda)$")
    ax.set_title("LightGCN polynomial filter — not monotone, leaks high freq")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Right: PPR-LightGCN at different alpha (K=3) + the rational limit
    ax = axes[1]
    for a in [0.05, 0.1, 0.2, 0.3]:
        ax.plot(lam, g_K(lam, K, a), label=fr"PPR K={K}, $\alpha$={a}")
    ax.plot(lam, p_ppr(lam, 0.1), "k--", label=r"PPR limit ($K\!\to\!\infty$, $\alpha$=0.1)")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_xlabel(r"$\lambda$  (eigenvalue of $\tilde{A}$)")
    ax.set_ylabel(r"filter response $p(\lambda)$")
    ax.set_title("PPR-LightGCN — monotone, suppresses high freq")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    print_table(K=3, alpha=0.1)
    make_plot()