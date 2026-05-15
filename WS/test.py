#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduce Fig.1 (L1 baseline) in:
Peixoto (2025) - Network Reconstruction via the Minimum Description Length Principle

Paper setup (Fig.1):
- Graph: Zachary karate club (N=34, E=78)
- True weights: for each true edge, W_ij ~ Normal(mu=N/(2E), sigma=0.01), iid
- Dynamics: kinetic Ising (synchronous update), M=1000 transitions
- Inference baseline: L1-regularized MAP with symmetric W:
    maximize  log P(X | W) - lambda * sum_{i<j} |W_ij|
  equivalently minimize:
    F(W) = -log P(X|W) + lambda * ||W||_{1, upper}

This script:
- Generates data exactly as above (with fixed seeds).
- Fits symmetric L1-MAP using monotone FISTA + backtracking (strict decrease).
- Evaluates similarity:
    weighted similarity  s_w = sum min(|W|,|W*|) / sum max(|W|,|W*|)
    unweighted similarity s_u = Jaccard(edge-set(W), edge-set(W*))
- Produces Fig.1-like summary plots and network visualizations.
"""
import matplotlib
matplotlib.use("Agg")  # 不用GUI，最稳

import argparse
import math
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


# -----------------------------
# Utilities
# -----------------------------
def soft_threshold(x: np.ndarray, tau: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)


def upper_indices(n: int):
    return np.triu_indices(n, 1)


def build_symmetric_from_upper(w_upper: np.ndarray, n: int, iu):
    W = np.zeros((n, n), dtype=float)
    W[iu] = w_upper
    W[(iu[1], iu[0])] = w_upper
    return W


def karate_true_W(seed_w: int = 1, sigma: float = 0.01):
    G = nx.karate_club_graph()
    n = G.number_of_nodes()
    e = G.number_of_edges()
    mu = n / (2.0 * e)
    rng = np.random.default_rng(seed_w)
    W = np.zeros((n, n), dtype=float)
    for u, v in G.edges():
        w = rng.normal(mu, sigma)
        W[u, v] = W[v, u] = w
    np.fill_diagonal(W, 0.0)
    return G, W


def sample_kinetic_ising(W: np.ndarray, M: int = 1000, seed_x: int = 2, theta=None):
    """
    Synchronous kinetic Ising:
      P(x_i(t+1)=+1 | x(t)) = 1 / (1 + exp(-2 * (sum_j W_ji x_j(t) + theta_i)))
    Note: W is symmetric in this experiment.
    """
    rng = np.random.default_rng(seed_x)
    n = W.shape[0]
    if theta is None:
        theta = np.zeros(n, dtype=float)
    else:
        theta = np.asarray(theta, dtype=float)

    X = np.empty((M + 1, n), dtype=np.int8)
    X[0] = rng.choice([-1, 1], size=n)

    for t in range(M):
        h = X[t].astype(float) @ W + theta
        p = 1.0 / (1.0 + np.exp(-2.0 * h))
        X[t + 1] = np.where(rng.random(n) < p, 1, -1)

    return X


# -----------------------------
# Objective / gradient
# -----------------------------
def neg_loglik_from_upper(w_upper, Xt, Xtp1, n, iu):
    W = build_symmetric_from_upper(w_upper, n, iu)
    h = Xt @ W  # (T, n)
    # -log P = sum_t,i [ log(2 cosh(h_{t,i})) - x_{t+1,i} * h_{t,i} ]
    return float(np.sum(np.log(2.0 * np.cosh(h)) - Xtp1 * h))


def grad_neg_loglik_upper(w_upper, Xt, Xtp1, n, iu):
    """
    Gradient wrt upper-triangle parameters (i<j) for symmetric W.
    If we let:
      A_{i,j} = sum_t (tanh(h_{t,i}) - x_{t+1,i}) * x_{t,j}
    then for symmetric params, grad_{i<j} = A_{i,j} + A_{j,i}.
    """
    W = build_symmetric_from_upper(w_upper, n, iu)
    h = Xt @ W
    diff = np.tanh(h) - Xtp1          # (T, n)
    A = diff.T @ Xt                   # (n, n)
    G = A + A.T
    return G[iu].astype(float)


def objective(w_upper, lam, Xt, Xtp1, n, iu):
    return neg_loglik_from_upper(w_upper, Xt, Xtp1, n, iu) + lam * float(np.sum(np.abs(w_upper)))


def gradient_mapping_norm(w_upper, grad_upper, step, lam):
    """
    Gradient mapping for composite objective f(w)+lam*|w|:
      G_step(w) = (1/step) * (w - prox_{step*lam}(w - step*grad))
    Norm->0 indicates stationarity / optimality.
    """
    prox = soft_threshold(w_upper - step * grad_upper, step * lam)
    gm = (w_upper - prox) / (step + 1e-300)
    return float(np.linalg.norm(gm))


# -----------------------------
# Monotone FISTA + backtracking (strict convergence)
# -----------------------------
def fit_l1_symmetric_monotone_fista(
    lam: float,
    Xt: np.ndarray,
    Xtp1: np.ndarray,
    max_iter: int = 30000,
    tol_gm: float = 1e-6,
    step_init: float = 1e-3,
    bt_shrink: float = 0.5,
    bt_max: int = 60,
    verbose: bool = True,
):
    """
    Minimize:
      F(w) = -log P(X|w) + lam * ||w||_1
    where w are the upper-triangle params (symmetric W).
    Monotone FISTA ensures objective non-increasing.

    Returns:
      w_upper, info dict
    """
    T, n = Xt.shape
    iu = upper_indices(n)
    p = len(iu[0])

    w = np.zeros(p, dtype=float)
    y = w.copy()
    t = 1.0
    step = step_init

    Fw = objective(w, lam, Xt, Xtp1, n, iu)

    best_w = w.copy()
    best_F = Fw

    for it in range(1, max_iter + 1):
        # gradient at y
        gy = grad_neg_loglik_upper(y, Xt, Xtp1, n, iu)

        # backtracking line search to enforce descent in full objective
        ok = False
        for _ in range(bt_max):
            w_new = soft_threshold(y - step * gy, step * lam)
            F_new = objective(w_new, lam, Xt, Xtp1, n, iu)
            if F_new <= Fw + 1e-12:  # monotone decrease
                ok = True
                break
            step *= bt_shrink

        if not ok:
            # If backtracking fails, stop and return best found
            if verbose:
                print(f"[WARN] backtracking failed at iter {it}, stop.")
            break

        # update best
        if F_new < best_F:
            best_F = F_new
            best_w = w_new.copy()

        # gradient mapping norm (stationarity measure)
        gm = gradient_mapping_norm(w_new, grad_neg_loglik_upper(w_new, Xt, Xtp1, n, iu), step, lam)

        # Monotone FISTA extrapolation
        t_new = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
        y = w_new + ((t - 1.0) / t_new) * (w_new - w)

        # commit
        w = w_new
        t = t_new
        Fw = F_new

        if verbose and (it % 200 == 0 or it == 1):
            print(f"iter={it:6d}  F={Fw:.6e}  step={step:.2e}  gm={gm:.3e}")

        if gm < tol_gm and it > 50:
            if verbose:
                print(f"[OK] Converged: iter={it}, gm={gm:.3e}")
            break

        # (optional) slightly increase step if stable
        step *= 1.01

    info = {"final_iter": it, "final_F": Fw, "best_F": best_F}
    return best_w, info


# -----------------------------
# Similarities (as in paper)
# -----------------------------
def similarity_unweighted(W_true: np.ndarray, W_hat: np.ndarray, eps: float = 0.0):
    iu = upper_indices(W_true.shape[0])
    A = np.abs(W_true[iu]) > eps
    B = np.abs(W_hat[iu]) > eps
    inter = np.logical_and(A, B).sum()
    union = np.logical_or(A, B).sum()
    return float(inter / union) if union > 0 else 1.0


def similarity_weighted(W_true: np.ndarray, W_hat: np.ndarray):
    iu = upper_indices(W_true.shape[0])
    a = np.abs(W_true[iu])
    b = np.abs(W_hat[iu])
    num = np.minimum(a, b).sum()
    den = np.maximum(a, b).sum()
    return float(num / den) if den > 0 else 1.0


def count_edges(W_hat: np.ndarray, eps: float = 0.0):
    iu = upper_indices(W_hat.shape[0])
    return int((np.abs(W_hat[iu]) > eps).sum())


# -----------------------------
# (Optional) 5-fold CV for lambda selection (can be slow)
# -----------------------------
def heldout_loglik(W_hat: np.ndarray, Xt_te: np.ndarray, Xtp1_te: np.ndarray):
    h = Xt_te @ W_hat
    ll = np.sum(Xtp1_te * h - np.log(2.0 * np.cosh(h)))
    return float(ll / Xt_te.shape[0])


def kfold_splits(T: int, k: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = np.arange(T)
    rng.shuffle(idx)
    return np.array_split(idx, k)


def cv_score_lambda(
    lam: float,
    Xt: np.ndarray,
    Xtp1: np.ndarray,
    k: int = 5,
    seed: int = 0,
    solver_kwargs=None,
):
    if solver_kwargs is None:
        solver_kwargs = {}
    T = Xt.shape[0]
    folds = kfold_splits(T, k=k, seed=seed)
    scores = []
    for f in range(k):
        te = folds[f]
        tr = np.hstack([folds[j] for j in range(k) if j != f])
        w_u, _ = fit_l1_symmetric_monotone_fista(
            lam, Xt[tr], Xtp1[tr], verbose=False, **solver_kwargs
        )
        n = Xt.shape[1]
        iu = upper_indices(n)
        W_hat = build_symmetric_from_upper(w_u, n, iu)
        scores.append(heldout_loglik(W_hat, Xt[te], Xtp1[te]))
    return float(np.mean(scores)), float(np.std(scores))


# -----------------------------
# Plot helpers
# -----------------------------
def draw_network(ax, G, pos, W_true, W_hat, title):
    ax.set_title(title, fontsize=10)
    nx.draw_networkx_nodes(G, pos=pos, ax=ax, node_size=110, linewidths=0.0)

    iu = upper_indices(W_hat.shape[0])
    edges = [(i, j, W_hat[i, j]) for i, j in zip(*iu) if abs(W_hat[i, j]) > 0.0]
    edges.sort(key=lambda t: abs(t[2]))
    maxw = np.max(np.abs([w for _, _, w in edges])) if edges else 1.0
    maxw = max(maxw, 1e-12)

    for i, j, w in edges:
        # blue: true edge; red: spurious edge
        color = "tab:blue" if (W_true[i, j] != 0.0) else "tab:red"
        width = 0.4 + 3.6 * (abs(w) / maxw)
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                color=color, linewidth=width, alpha=0.85)
    ax.axis("off")


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=1000, help="number of transitions")
    parser.add_argument("--seed_w", type=int, default=1, help="seed for true weights")
    parser.add_argument("--seed_x", type=int, default=2, help="seed for dynamics")
    parser.add_argument("--sigma", type=float, default=0.01, help="std of true weights")
    parser.add_argument("--lams", type=float, nargs="+", default=[30.8, 246.6],
                        help="lambda values to fit (paper highlights: 30.8 246.6)")
    parser.add_argument("--do_grid", action="store_true",
                        help="also run a lambda grid for curves (slower)")
    parser.add_argument("--grid", type=float, nargs="+",
                        default=[1, 3, 10, 30.8, 100, 246.6, 500, 1000],
                        help="lambda grid if --do_grid is set")
    parser.add_argument("--do_cv", action="store_true",
                        help="run 5-fold CV for each lambda (slow)")
    parser.add_argument("--max_iter", type=int, default=30000)
    parser.add_argument("--tol_gm", type=float, default=1e-6)
    parser.add_argument("--step_init", type=float, default=1e-3)
    parser.add_argument("--out", type=str, default="fig1_paper_L1_strict.png")
    args = parser.parse_args()

    # 1) Generate data exactly as in paper
    G, W_true = karate_true_W(seed_w=args.seed_w, sigma=args.sigma)
    X = sample_kinetic_ising(W_true, M=args.M, seed_x=args.seed_x, theta=np.zeros(W_true.shape[0]))
    Xt = X[:-1].astype(float)
    Xtp1 = X[1:].astype(float)
    n = Xt.shape[1]
    iu = upper_indices(n)

    solver_kwargs = dict(
        max_iter=args.max_iter,
        tol_gm=args.tol_gm,
        step_init=args.step_init,
        verbose=True
    )

    # choose which lambdas to compute for curves
    lam_list = args.grid if args.do_grid else args.lams

    rows = []
    for lam in lam_list:
        print("\n" + "=" * 72)
        print(f"Fitting lambda={lam}")
        w_u, info = fit_l1_symmetric_monotone_fista(lam, Xt, Xtp1, **solver_kwargs)
        W_hat = build_symmetric_from_upper(w_u, n, iu)

        E_hat = count_edges(W_hat, eps=0.0)
        s_w = similarity_weighted(W_true, W_hat)
        s_u = similarity_unweighted(W_true, W_hat, eps=0.0)

        cv_mean = cv_std = None
        if args.do_cv:
            cv_mean, cv_std = cv_score_lambda(
                lam, Xt, Xtp1, k=5, seed=0,
                solver_kwargs=dict(max_iter=args.max_iter, tol_gm=args.tol_gm,
                                   step_init=args.step_init)
            )

        print(f"lambda={lam:8.3g}  E={E_hat:4d}  s_w={s_w:.3f}  s_u={s_u:.3f}"
              + (f"  CV={cv_mean:.4f}±{cv_std:.4f}" if args.do_cv else ""))

        rows.append(dict(
            lam=float(lam), W=W_hat, E=E_hat, s_w=s_w, s_u=s_u,
            cv_mean=cv_mean, cv_std=cv_std
        ))

    # 2) Make a Fig.1-like plot
    pos = nx.spring_layout(G, seed=7)

    # pick the two paper-highlight lambdas if present, else first two
    def get_row(lam):
        for r in rows:
            if abs(r["lam"] - lam) < 1e-12:
                return r
        return None

    r1 = get_row(30.8) or rows[0]
    r2 = get_row(246.6) or (rows[1] if len(rows) > 1 else rows[0])

    # curves
    lam_arr = np.array([r["lam"] for r in rows], dtype=float)
    s_w_arr = np.array([r["s_w"] for r in rows], dtype=float)
    s_u_arr = np.array([r["s_u"] for r in rows], dtype=float)
    E_arr = np.array([r["E"] for r in rows], dtype=int)

    fig = plt.figure(figsize=(13, 8))

    ax1 = plt.subplot2grid((2, 3), (0, 0))
    ax1.plot(lam_arr, s_w_arr, "-o", markersize=4, label="weighted similarity")
    ax1.plot(lam_arr, s_u_arr, "-o", markersize=4, label="unweighted similarity")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"$\lambda$")
    ax1.set_ylabel("similarity")
    ax1.axvline(30.8, linestyle="--", linewidth=1)
    ax1.axvline(246.6, linestyle="--", linewidth=1)
    ax1.legend(fontsize=9)

    ax2 = plt.subplot2grid((2, 3), (0, 1))
    if args.do_cv:
        cvm = np.array([r["cv_mean"] for r in rows], dtype=float)
        cvs = np.array([r["cv_std"] for r in rows], dtype=float)
        ax2.errorbar(lam_arr, cvm, yerr=cvs, fmt="-o", markersize=4)
        ax2.set_ylabel("5-fold held-out loglik / transition")
    else:
        ax2.text(0.5, 0.5, "CV disabled (use --do_cv)\n(this panel matches Fig.1 middle)",
                 ha="center", va="center")
        ax2.set_ylabel("")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"$\lambda$")
    ax2.axvline(30.8, linestyle="--", linewidth=1)
    ax2.axvline(246.6, linestyle="--", linewidth=1)

    ax3 = plt.subplot2grid((2, 3), (0, 2))
    ax3.plot(lam_arr, E_arr, "-o", markersize=4)
    ax3.set_xscale("log")
    ax3.set_xlabel(r"$\lambda$")
    ax3.set_ylabel("# inferred nonzero edges")
    ax3.axvline(30.8, linestyle="--", linewidth=1)
    ax3.axvline(246.6, linestyle="--", linewidth=1)

    ax4 = plt.subplot2grid((2, 3), (1, 0))
    draw_network(ax4, G, pos, W_true, r1["W"],
                 f"lambda={r1['lam']:.1f}\nE={r1['E']}, s_w={r1['s_w']:.2f}, s_u={r1['s_u']:.2f}")

    ax5 = plt.subplot2grid((2, 3), (1, 1))
    draw_network(ax5, G, pos, W_true, r2["W"],
                 f"lambda={r2['lam']:.1f}\nE={r2['E']}, s_w={r2['s_w']:.2f}, s_u={r2['s_u']:.2f}")

    ax6 = plt.subplot2grid((2, 3), (1, 2))
    ax6.axis("off")
    ax6.text(
        0.0, 1.0,
        "Paper-reported (Fig.1):\n"
        "  lambda≈30.8 -> E=278, (s_w=0.83, s_u=0.44)\n"
        "  lambda≈246.6 -> E=79, (s_w=0.67, s_u=0.99)\n\n"
        "Tips to match paper even closer:\n"
        "- increase --max_iter (e.g. 80000)\n"
        "- tighten --tol_gm (e.g. 1e-7)\n"
        "- enable --do_grid to see full curves\n"
        "- enable --do_cv to replicate the CV panel\n",
        va="top", fontsize=10
    )

    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print("\nSaved:", args.out)


if __name__ == "__main__":
    main()
