#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Self-contained MDL+SBM-style reconstruction helper for Fig. 3(d) of
Peixoto PRX 2025, written without runtime calls to graph-tool.

Design goal
-----------
This script is not a literal reimplementation of graph-tool's internal C++ MCMC,
which is not realistically reproducible line-for-line from the paper alone.
However, it is intentionally aligned to the *mechanism* used by the paper and by
`PseudoIsingBlockState`:

1) zero-valued equilibrium Ising pseudolikelihood on x in {-1,0,1};
2) explicit sparse symmetric edge set W (not a low-rank block mean field);
3) explicit quantized edge-weight categories xvals;
4) explicit quantized node-bias categories tvals;
5) an SBM prior acting on the sparse support A = 1[W != 0], rather than replacing
   the network by a block-interaction mean field.

The optimization is a greedy coordinate / activation heuristic inspired by the
paper's discussion of NN-descent-style edge proposals and graph-tool's sweep
schedule, but is entirely implemented here in NumPy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-12
LOG2 = math.log(2.0)


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------


@dataclass
class QuantizationResult:
    values: np.ndarray           # representative values, shape (K,)
    ids: np.ndarray              # assignment ids, shape (n,)
    quantized: np.ndarray        # quantized vector, shape (n,)
    cost: float


@dataclass
class FitResult:
    B: int
    b: np.ndarray                # block assignments
    theta: np.ndarray            # node biases after quantization
    theta_ids: np.ndarray
    tvals: np.ndarray
    W: np.ndarray                # dense symmetric quantized weight matrix
    weight_values: np.ndarray    # active edge values in upper triangle
    weight_ids: np.ndarray       # category ids for active edges
    xvals: np.ndarray
    train_loglik: float
    train_obj: float
    edges: int
    active_block_pairs: int
    theta_std: float
    theta_unique: int
    best_round: int
    history: List[Dict[str, float]]


# -----------------------------------------------------------------------------
# Basic utilities
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Self-contained MDL+SBM-style Fig. 3(d) helper without graph-tool runtime calls."
    )
    p.add_argument(
        "--data",
        default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz",
        help="Path to votes_2007_2010_cleaned_N623_M619.npz",
    )
    p.add_argument("--outdir", default="out_fig3d_mdl_sbm_graphlike_selfcontained")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--B-candidates", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 10])

    p.add_argument("--pca-dim", type=int, default=6)
    p.add_argument("--kmeans-restarts", type=int, default=8)
    p.add_argument("--kmeans-niter", type=int, default=80)

    p.add_argument("--theta-bins-init", type=int, default=7)
    p.add_argument("--theta-warmup-rounds", type=int, default=3)
    p.add_argument("--max-theta-cats", type=int, default=8)
    p.add_argument("--max-weight-cats", type=int, default=6)
    p.add_argument("--qbits-t", type=float, default=16.0)
    p.add_argument("--qbits-x", type=float, default=16.0)

    p.add_argument("--full-rounds", type=int, default=40)
    p.add_argument("--stall-rounds", type=int, default=8)
    p.add_argument("--reassign-period", type=int, default=4)
    p.add_argument("--top-add", type=int, default=180)
    p.add_argument("--top-existing", type=int, default=1200)
    p.add_argument("--max-degree-proposals", type=int, default=12)

    p.add_argument("--field-clip", type=float, default=6.0)
    p.add_argument("--theta-clip", type=float, default=4.0)
    p.add_argument("--weight-clip", type=float, default=2.5)
    p.add_argument("--ridge", type=float, default=1e-2)
    p.add_argument("--min-improve", type=float, default=1e-3)

    p.add_argument("--edge-activate-thresh", type=float, default=5e-4)
    p.add_argument("--edge-delete-thresh", type=float, default=2e-4)
    p.add_argument("--l1-shrink-proposal", type=float, default=0.0)

    p.add_argument("--structure-weight", type=float, default=1.0)
    p.add_argument("--partition-code-weight", type=float, default=1.0)
    p.add_argument("--theta-prior-weight", type=float, default=0.15)
    p.add_argument("--weight-prior-weight", type=float, default=0.35)

    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def load_votes(path: str) -> np.ndarray:
    data = np.load(path)
    X = data["X"] if "X" in data else data[data.files[0]]
    X = np.asarray(X, dtype=np.int8)
    vals = set(np.unique(X).tolist())
    if not vals.issubset({-1, 0, 1}):
        raise ValueError(f"Unexpected vote values: {sorted(vals)}")
    return X


def make_folds(n_cols: int, folds: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n_cols, dtype=np.int64)
    rng.shuffle(idx)
    return [x.astype(np.int64) for x in np.array_split(idx, folds)]


def safe_log(x: np.ndarray) -> np.ndarray:
    return np.log(np.clip(x, EPS, None))


def logcomb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("inf")
    return math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)


def standardize_columns(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    mu = A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return (A - mu) / sd


# -----------------------------------------------------------------------------
# Row features / k-means initialization
# -----------------------------------------------------------------------------


def build_row_features(X: np.ndarray, pca_dim: int) -> np.ndarray:
    Xf = X.astype(float)
    pos = (Xf == 1).mean(axis=1)
    neg = (Xf == -1).mean(axis=1)
    zer = (Xf == 0).mean(axis=1)
    mean = Xf.mean(axis=1)
    std = Xf.std(axis=1)
    feats = [mean, std, pos, neg, zer]

    k = min(pca_dim, min(X.shape) - 1)
    if k > 0:
        Xc = Xf - Xf.mean(axis=1, keepdims=True)
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        pcs = U[:, :k] * S[:k]
        for j in range(k):
            feats.append(pcs[:, j])
    return standardize_columns(np.column_stack(feats))


def kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=float)
    first = rng.integers(0, n)
    centers[0] = X[first]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        probs = d2 / np.clip(d2.sum(), EPS, None)
        idx = rng.choice(n, p=probs)
        centers[j] = X[idx]
        d2 = np.minimum(d2, ((X - centers[j]) ** 2).sum(axis=1))
    return centers


def run_kmeans(X: np.ndarray, k: int, niter: int, restarts: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    best_labels = None
    best_inertia = np.inf
    for _ in range(restarts):
        centers = kmeans_pp_init(X, k, rng)
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(niter):
            d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = np.argmin(d2, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                idx = np.where(labels == j)[0]
                if idx.size == 0:
                    far = np.argmax(np.min(d2, axis=1))
                    centers[j] = X[far]
                    labels[far] = j
                else:
                    centers[j] = X[idx].mean(axis=0)
        inertia = ((X - centers[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    assert best_labels is not None
    return best_labels


# -----------------------------------------------------------------------------
# Zero-valued Ising pseudolikelihood
# -----------------------------------------------------------------------------


def _log1p_2cosh_stable(z: np.ndarray) -> np.ndarray:
    a = np.abs(z)
    return a + np.log1p(np.exp(-a) + np.exp(-2.0 * a))


def mean_given_field(h: np.ndarray) -> np.ndarray:
    eh = np.exp(np.clip(h, -50.0, 50.0))
    em = np.exp(np.clip(-h, -50.0, 50.0))
    den = 1.0 + eh + em
    return (eh - em) / den


def var_given_field(h: np.ndarray) -> np.ndarray:
    # d/dh E[x|h] for x in {-1,0,1}, P(x|h) ∝ exp(x h)
    c = np.cosh(np.clip(h, -50.0, 50.0))
    return (2.0 * c + 4.0) / np.clip((1.0 + 2.0 * c) ** 2, EPS, None)


def pseudo_loglik(X: np.ndarray, H: np.ndarray) -> float:
    return float(np.sum(X.astype(float) * H - _log1p_2cosh_stable(H), dtype=np.float64))


def pseudo_stats(X: np.ndarray, H: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    mu = mean_given_field(H)
    var = var_given_field(H)
    resid = X.astype(float) - mu
    return pseudo_loglik(X, H), resid, var


def explicit_holdout_loglik(X_test: np.ndarray, W: np.ndarray, theta: np.ndarray, field_clip: float) -> float:
    H = np.clip(theta[:, None] + W @ X_test.astype(float), -field_clip, field_clip)
    return pseudo_loglik(X_test, H)


def empirical_theta_init(X: np.ndarray) -> np.ndarray:
    p_pos = np.clip((X == 1).mean(axis=1), EPS, None)
    p_neg = np.clip((X == -1).mean(axis=1), EPS, None)
    theta = 0.5 * np.log(p_pos / p_neg)
    return theta.astype(float)


# -----------------------------------------------------------------------------
# Quantization utilities (1D)
# -----------------------------------------------------------------------------


def _unique_sorted(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return np.zeros(0, dtype=float)
    return np.unique(np.asarray(x, dtype=float))


def init_centers_1d(x: np.ndarray, k: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, k + 2)[1:-1]
    centers = np.quantile(x, qs)
    centers = np.asarray(centers, dtype=float)
    if centers.ndim == 0:
        centers = centers.reshape(1)
    return centers


def kmeans_1d(x: np.ndarray, k: int, niter: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=np.int64)
    uniq = np.unique(x)
    if uniq.size <= k:
        centers = uniq.copy()
        d = np.abs(x[:, None] - centers[None, :])
        ids = np.argmin(d, axis=1)
        return centers, ids
    centers = init_centers_1d(x, k)
    ids = np.zeros(x.size, dtype=np.int64)
    for _ in range(niter):
        d = np.abs(x[:, None] - centers[None, :])
        new_ids = np.argmin(d, axis=1)
        if np.array_equal(new_ids, ids):
            break
        ids = new_ids
        for j in range(k):
            idx = np.where(ids == j)[0]
            if idx.size > 0:
                centers[j] = x[idx].mean()
            else:
                centers[j] = x[np.random.randint(0, x.size)]
        centers = np.sort(centers)
    d = np.abs(x[:, None] - centers[None, :])
    ids = np.argmin(d, axis=1)
    return centers, ids


def theta_prior_cost(theta_ids: np.ndarray, tvals: np.ndarray, qbits_t: float) -> float:
    N = int(theta_ids.size)
    if N == 0:
        return 0.0
    K = int(len(tvals))
    counts = np.bincount(theta_ids, minlength=K).astype(np.int64)
    cost = math.lgamma(N + 1.0) - float(np.sum([math.lgamma(int(c) + 1.0) for c in counts]))
    cost += logcomb(N - 1, K - 1) if K >= 1 else 0.0
    nz = np.abs(tvals[np.abs(tvals) > 1e-14])
    if nz.size > 0:
        lam = 1.0 / max(float(np.mean(nz)), 1e-8)
        cost += float(lam * np.sum(nz))
    cost += K * qbits_t * LOG2
    return float(cost)


def weight_prior_cost(weight_ids: np.ndarray, xvals: np.ndarray, qbits_x: float) -> float:
    E = int(weight_ids.size)
    if E == 0:
        return 0.0
    K = int(len(xvals))
    counts = np.bincount(weight_ids, minlength=K).astype(np.int64)
    cost = math.lgamma(E + 1.0) - float(np.sum([math.lgamma(int(c) + 1.0) for c in counts]))
    cost += math.log(E + 1.0)
    if K > 0:
        cost += logcomb(max(E - 1, 0), K - 1) if K >= 1 else 0.0
        nz = np.abs(xvals[np.abs(xvals) > 1e-14])
        if nz.size > 0:
            lam = 1.0 / max(float(np.mean(nz)), 1e-8)
            cost += float(lam * np.sum(nz))
        cost += K * qbits_x * LOG2
    return float(cost)


def quantize_theta(
    theta_cont: np.ndarray,
    X: np.ndarray,
    W: np.ndarray,
    args: argparse.Namespace,
    prior_scale: float = 1.0,
    min_k: int = 1,
) -> QuantizationResult:
    maxk = min(args.max_theta_cats, theta_cont.size)
    min_k = max(1, min(min_k, maxk))
    best: Optional[QuantizationResult] = None
    for k in range(min_k, maxk + 1):
        centers, ids = kmeans_1d(theta_cont, k, niter=40)
        qtheta = centers[ids]
        H = np.clip(qtheta[:, None] + W @ X.astype(float), -args.field_clip, args.field_clip)
        ll = pseudo_loglik(X, H)
        cost = -ll + prior_scale * args.theta_prior_weight * theta_prior_cost(ids, centers, args.qbits_t)
        cand = QuantizationResult(values=centers, ids=ids, quantized=qtheta, cost=float(cost))
        if best is None or cand.cost < best.cost:
            best = cand
    assert best is not None
    return best


def upper_active_entries(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    iu, ju = np.triu_indices(W.shape[0], 1)
    vals = W[iu, ju]
    mask = np.abs(vals) > 1e-14
    return iu[mask], ju[mask], vals[mask]


def dense_from_edges(n: int, iu: np.ndarray, ju: np.ndarray, vals: np.ndarray) -> np.ndarray:
    W = np.zeros((n, n), dtype=float)
    W[iu, ju] = vals
    W[ju, iu] = vals
    return W


def quantize_weights(
    W_cont: np.ndarray,
    X: np.ndarray,
    theta: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    iu, ju, vals = upper_active_entries(W_cont)
    E = vals.size
    if E == 0:
        W0 = np.zeros_like(W_cont)
        return W0, np.zeros(0, dtype=int), np.zeros(0, dtype=float), np.zeros(0, dtype=float), 0.0

    maxk = min(args.max_weight_cats, E)
    best = None
    for k in range(1, maxk + 1):
        centers, ids = kmeans_1d(vals, k, niter=40)
        qvals = centers[ids]
        Wq = dense_from_edges(W_cont.shape[0], iu, ju, qvals)
        H = np.clip(theta[:, None] + Wq @ X.astype(float), -args.field_clip, args.field_clip)
        ll = pseudo_loglik(X, H)
        cost = -ll + args.weight_prior_weight * weight_prior_cost(ids, centers, args.qbits_x)
        cand = (cost, Wq, ids, centers, qvals)
        if best is None or cand[0] < best[0]:
            best = cand
    assert best is not None
    _, Wq, ids, centers, qvals = best
    return Wq, ids, centers, qvals, float(best[0])


# -----------------------------------------------------------------------------
# SBM-style structural code for support A
# -----------------------------------------------------------------------------


def partition_code_cost(b: np.ndarray, B: int) -> float:
    N = int(len(b))
    counts = np.bincount(b, minlength=B).astype(np.int64)
    if np.any(counts == 0):
        return float("inf")
    cost = math.lgamma(N + 1.0) - float(np.sum([math.lgamma(int(c) + 1.0) for c in counts]))
    cost += logcomb(N - 1, B - 1)
    return float(cost)


def adjacency_block_cost(A: np.ndarray, b: np.ndarray, B: int) -> Tuple[float, int]:
    n = A.shape[0]
    counts = np.bincount(b, minlength=B).astype(np.int64)
    if np.any(counts == 0):
        return float("inf"), 0
    cost = partition_code_cost(b, B)
    active_pairs = 0
    for r in range(B):
        nr = int(counts[r])
        idxr = np.where(b == r)[0]
        for s in range(r, B):
            ns = int(counts[s])
            if r == s:
                n_pairs = nr * (nr - 1) // 2
                if n_pairs <= 0:
                    continue
                sub = A[np.ix_(idxr, idxr)]
                e = int(np.triu(sub, 1).sum())
            else:
                idxs = np.where(b == s)[0]
                n_pairs = nr * ns
                if n_pairs <= 0:
                    continue
                e = int(A[np.ix_(idxr, idxs)].sum())
            cost += logcomb(n_pairs, e)
            if e > 0:
                active_pairs += 1
    return float(cost), int(active_pairs)


# -----------------------------------------------------------------------------
# Full objective and scoring
# -----------------------------------------------------------------------------


def full_objective(
    X: np.ndarray,
    W: np.ndarray,
    theta: np.ndarray,
    theta_ids: np.ndarray,
    tvals: np.ndarray,
    weight_ids: np.ndarray,
    xvals: np.ndarray,
    b: np.ndarray,
    B: int,
    args: argparse.Namespace,
) -> Tuple[float, float, int, int]:
    H = np.clip(theta[:, None] + W @ X.astype(float), -args.field_clip, args.field_clip)
    ll = pseudo_loglik(X, H)
    A = (np.abs(W) > 1e-14).astype(np.int8)
    np.fill_diagonal(A, 0)
    s_cost, active_pairs = adjacency_block_cost(A, b, B)
    obj = -ll
    obj += args.structure_weight * s_cost
    obj += args.theta_prior_weight * theta_prior_cost(theta_ids, tvals, args.qbits_t)
    obj += args.weight_prior_weight * weight_prior_cost(weight_ids, xvals, args.qbits_x)
    edges = int(np.triu(A, 1).sum())
    return float(obj), float(ll), edges, active_pairs


def compute_scores(X_test: np.ndarray, X_train: np.ndarray, W: np.ndarray, theta: np.ndarray, field_clip: float) -> Dict[str, float]:
    H = np.clip(theta[:, None] + W @ X_test.astype(float), -field_clip, field_clip)
    lp_all = X_test.astype(float) * H - _log1p_2cosh_stable(H)
    mask_nonzero = (X_test != 0)

    scores: Dict[str, float] = {}
    scores["counts_all"] = float(X_test.size)
    scores["counts_nonzero"] = float(mask_nonzero.sum())
    scores["counts_pos"] = float((X_test == 1).sum())
    scores["counts_neg"] = float((X_test == -1).sum())
    scores["explicit_all_sum"] = float(lp_all.sum())
    scores["explicit_nonzero_3state_sum"] = float(lp_all[mask_nonzero].sum())

    mu = mean_given_field(H)
    p0 = np.clip(1.0 - np.abs(mu), EPS, None)  # not exact, only for stable conditioning baseline use below? no.
    # exact conditional probabilities
    eh = np.exp(np.clip(H, -50.0, 50.0))
    em = np.exp(np.clip(-H, -50.0, 50.0))
    den = 1.0 + eh + em
    pp = eh / den
    pm = em / den
    p_nz = np.clip(pp + pm, EPS, None)
    pp2 = pp / p_nz
    pm2 = pm / p_nz
    lp_nonzero2 = np.zeros_like(H)
    lp_nonzero2[X_test == 1] = np.log(np.clip(pp2[X_test == 1], EPS, None))
    lp_nonzero2[X_test == -1] = np.log(np.clip(pm2[X_test == -1], EPS, None))
    scores["explicit_nonzero_2state_sum"] = float(lp_nonzero2[mask_nonzero].sum())

    n_all = max(int(scores["counts_all"]), 1)
    n_nz = max(int(scores["counts_nonzero"]), 1)
    Tt = X_test.shape[1]
    scores["explicit_all_mean_per_selected"] = float(scores["explicit_all_sum"] / n_all)
    scores["explicit_nonzero_3state_mean_per_selected"] = float(scores["explicit_nonzero_3state_sum"] / n_nz)
    scores["explicit_nonzero_2state_mean_per_selected"] = float(scores["explicit_nonzero_2state_sum"] / n_nz)
    scores["explicit_all_mean_over_columns"] = float(scores["explicit_all_sum"] / Tt)
    scores["explicit_nonzero_3state_mean_over_columns"] = float(scores["explicit_nonzero_3state_sum"] / Tt)
    scores["explicit_nonzero_2state_mean_over_columns"] = float(scores["explicit_nonzero_2state_sum"] / Tt)

    scores["baseline_uniform_all_sum"] = float(n_all * math.log(1.0 / 3.0))
    scores["baseline_uniform_nonzero_3state_sum"] = float(n_nz * math.log(1.0 / 3.0))
    scores["baseline_uniform_nonzero_2state_sum"] = float(n_nz * math.log(1.0 / 2.0))

    row_pos = np.clip((X_train == 1).mean(axis=1), EPS, None)
    row_zero = np.clip((X_train == 0).mean(axis=1), EPS, None)
    row_neg = np.clip((X_train == -1).mean(axis=1), EPS, None)
    row_pos_m = np.broadcast_to(row_pos[:, None], X_test.shape)
    row_zero_m = np.broadcast_to(row_zero[:, None], X_test.shape)
    row_neg_m = np.broadcast_to(row_neg[:, None], X_test.shape)
    lp_row = np.zeros_like(X_test, dtype=float)
    lp_row[X_test == 1] = np.log(row_pos_m[X_test == 1])
    lp_row[X_test == 0] = np.log(row_zero_m[X_test == 0])
    lp_row[X_test == -1] = np.log(row_neg_m[X_test == -1])
    scores["baseline_independent_row_sum"] = float(lp_row.sum())

    H0 = np.clip(theta[:, None], -field_clip, field_clip)
    lp_theta_only = X_test.astype(float) * H0 - _log1p_2cosh_stable(H0)
    scores["baseline_theta_only_all_sum"] = float(lp_theta_only.sum())
    scores["baseline_theta_only_nonzero_sum"] = float(lp_theta_only[mask_nonzero].sum())

    scores["delta_all_minus_uniform_all"] = float(scores["explicit_all_sum"] - scores["baseline_uniform_all_sum"])
    scores["delta_all_minus_independent_row"] = float(scores["explicit_all_sum"] - scores["baseline_independent_row_sum"])
    scores["delta_all_minus_theta_only"] = float(scores["explicit_all_sum"] - scores["baseline_theta_only_all_sum"])
    scores["delta_nonzero_3state_minus_uniform_nonzero_3state"] = float(scores["explicit_nonzero_3state_sum"] - scores["baseline_uniform_nonzero_3state_sum"])
    scores["delta_nonzero_2state_minus_uniform_nonzero_2state"] = float(scores["explicit_nonzero_2state_sum"] - scores["baseline_uniform_nonzero_2state_sum"])
    scores["delta_nonzero_3state_minus_theta_only_nonzero"] = float(scores["explicit_nonzero_3state_sum"] - scores["baseline_theta_only_nonzero_sum"])
    return scores


# -----------------------------------------------------------------------------
# Edge proposals / support optimization
# -----------------------------------------------------------------------------


def upper_triangle_scores(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    iu, ju = np.triu_indices(S.shape[0], 1)
    vals = S[iu, ju]
    return iu, ju, vals


def top_pairs_by_score(S: np.ndarray, k: int, active_mask: Optional[np.ndarray] = None, want_active: bool = False) -> List[Tuple[int, int]]:
    iu, ju, vals = upper_triangle_scores(S)
    mask = np.ones_like(vals, dtype=bool)
    if active_mask is not None:
        active_upper = active_mask[iu, ju]
        mask &= active_upper if want_active else (~active_upper)
    iu = iu[mask]
    ju = ju[mask]
    vals = np.abs(vals[mask])
    if vals.size == 0:
        return []
    k = min(k, vals.size)
    idx = np.argpartition(vals, -k)[-k:]
    order = idx[np.argsort(-vals[idx])]
    return [(int(iu[t]), int(ju[t])) for t in order]


def local_pair_loglik(X: np.ndarray, Hi: np.ndarray, Hj: np.ndarray, i: int, j: int) -> float:
    xi = X[i].astype(float)
    xj = X[j].astype(float)
    return float(np.sum(xi * Hi - _log1p_2cosh_stable(Hi)) + np.sum(xj * Hj - _log1p_2cosh_stable(Hj)))


def block_pair_add_remove_penalty(
    b: np.ndarray,
    A: np.ndarray,
    i: int,
    j: int,
    add: bool,
) -> float:
    # Marginal change of log C(n_rs, e_rs) for the corresponding block pair.
    bi = int(b[i])
    bj = int(b[j])
    B = int(np.max(b)) + 1
    idxi = np.where(b == bi)[0]
    idxj = np.where(b == bj)[0]
    if bi == bj:
        n_pairs = len(idxi) * (len(idxi) - 1) // 2
        e = int(np.triu(A[np.ix_(idxi, idxi)], 1).sum())
    else:
        n_pairs = len(idxi) * len(idxj)
        e = int(A[np.ix_(idxi, idxj)].sum())
    if add:
        if e >= n_pairs:
            return float("inf")
        return logcomb(n_pairs, e + 1) - logcomb(n_pairs, e)
    else:
        if e <= 0:
            return float("inf")
        return logcomb(n_pairs, e - 1) - logcomb(n_pairs, e)


def update_theta_continuous(X: np.ndarray, W: np.ndarray, theta: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    H = np.clip(theta[:, None] + W @ X.astype(float), -args.field_clip, args.field_clip)
    _, resid, var = pseudo_stats(X, H)
    grad = resid.sum(axis=1)
    denom = np.clip(var.sum(axis=1) + args.ridge, EPS, None)
    theta_new = theta + grad / denom
    return np.clip(theta_new, -args.theta_clip, args.theta_clip)


def propose_edge_updates(
    X: np.ndarray,
    W: np.ndarray,
    theta: np.ndarray,
    b: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    n = X.shape[0]
    Xf = X.astype(float)
    active_mask = np.abs(W) > args.edge_activate_thresh
    np.fill_diagonal(active_mask, False)

    H = np.clip(theta[:, None] + W @ Xf, -args.field_clip, args.field_clip)
    _, resid, var = pseudo_stats(X, H)
    G = resid @ Xf.T
    sym_grad = G + G.T
    np.fill_diagonal(sym_grad, 0.0)

    proposals: List[Tuple[int, int]] = []
    proposals.extend(top_pairs_by_score(sym_grad, args.top_add, active_mask=active_mask, want_active=False))
    proposals.extend(top_pairs_by_score(sym_grad, args.top_existing, active_mask=active_mask, want_active=True))

    seen = set()
    unique_props: List[Tuple[int, int]] = []
    for i, j in proposals:
        key = (i, j) if i < j else (j, i)
        if key not in seen:
            seen.add(key)
            unique_props.append(key)

    A = active_mask.astype(np.int8)
    Wnew = W.copy()

    for i, j in unique_props:
        wi = float(Wnew[i, j])
        Hi = np.clip(theta[i] + Wnew[i] @ Xf, -args.field_clip, args.field_clip)
        Hj = np.clip(theta[j] + Wnew[j] @ Xf, -args.field_clip, args.field_clip)
        ll_old = local_pair_loglik(X, Hi, Hj, i, j)

        grad = float(sym_grad[i, j])
        denom = float(np.sum(var[i] * (Xf[j] ** 2) + var[j] * (Xf[i] ** 2)) + args.ridge)
        step = grad / max(denom, EPS)
        w_star = float(np.clip(wi + step, -args.weight_clip, args.weight_clip))
        if args.l1_shrink_proposal > 0:
            w_star = float(np.sign(w_star) * max(abs(w_star) - args.l1_shrink_proposal, 0.0))

        cands = [wi, 0.0, w_star]
        mid = 0.5 * (wi + w_star)
        cands.append(float(mid))
        # keep a few unique candidates, sorted by magnitude but with current first
        uniq: List[float] = []
        for c in cands:
            if all(abs(c - u) > 1e-8 for u in uniq):
                uniq.append(c)

        best_w = wi
        best_obj = 0.0
        old_active = abs(wi) > args.edge_activate_thresh

        for wj in uniq:
            if abs(wj) < args.edge_delete_thresh:
                wj = 0.0
            d = wj - wi
            if abs(d) < 1e-12:
                continue
            Hi_new = np.clip(Hi + d * Xf[j], -args.field_clip, args.field_clip)
            Hj_new = np.clip(Hj + d * Xf[i], -args.field_clip, args.field_clip)
            ll_new = local_pair_loglik(X, Hi_new, Hj_new, i, j)
            delta_obj = -(ll_new - ll_old)

            new_active = abs(wj) > args.edge_activate_thresh
            if new_active and not old_active:
                delta_obj += args.structure_weight * block_pair_add_remove_penalty(b, A, i, j, add=True)
            elif old_active and (not new_active):
                delta_obj += args.structure_weight * block_pair_add_remove_penalty(b, A, i, j, add=False)

            if delta_obj < best_obj - 1e-10:
                best_obj = delta_obj
                best_w = wj

        if abs(best_w - wi) > 1e-12:
            Wnew[i, j] = best_w
            Wnew[j, i] = best_w
            A[i, j] = A[j, i] = 1 if abs(best_w) > args.edge_activate_thresh else 0

    np.fill_diagonal(Wnew, 0.0)
    return Wnew


# -----------------------------------------------------------------------------
# Block reassignment (prior-only but structure-aware)
# -----------------------------------------------------------------------------


def block_degree_features(A: np.ndarray, b: np.ndarray, B: int) -> np.ndarray:
    n = A.shape[0]
    F = np.zeros((n, B), dtype=float)
    for r in range(B):
        idx = np.where(b == r)[0]
        if idx.size > 0:
            F[:, r] = A[:, idx].sum(axis=1)
    return F


def reassign_blocks(
    X: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    B: int,
    args: argparse.Namespace,
    seed: int,
) -> np.ndarray:
    if B <= 1:
        return b
    A = (np.abs(W) > args.edge_activate_thresh).astype(float)
    np.fill_diagonal(A, 0.0)
    base = build_row_features(X, args.pca_dim)
    degf = block_degree_features(A, b, B)
    feats = np.hstack([base, standardize_columns(degf)])
    b_new = run_kmeans(feats, B, args.kmeans_niter, max(2, args.kmeans_restarts // 2), seed)
    counts = np.bincount(b_new, minlength=B)
    if np.any(counts == 0):
        return b
    return b_new


# -----------------------------------------------------------------------------
# Fit loop for one B
# -----------------------------------------------------------------------------


def fit_for_B(X_train: np.ndarray, B: int, args: argparse.Namespace, seed: int) -> FitResult:
    rng = np.random.default_rng(seed + 10007 * B)
    n = X_train.shape[0]

    # 1) initialize blocks from vote-profile features
    if B == 1:
        b = np.zeros(n, dtype=np.int64)
    else:
        feats = build_row_features(X_train, args.pca_dim)
        b = run_kmeans(feats, B, args.kmeans_niter, args.kmeans_restarts, seed + 31 * B)

    # 2) initialize theta from empirical vote bias, then quantize immediately
    theta_cont = np.clip(empirical_theta_init(X_train), -args.theta_clip, args.theta_clip)
    W_cont = np.zeros((n, n), dtype=float)

    k0 = max(1, min(args.theta_bins_init, args.max_theta_cats, n))
    c0, ids0 = kmeans_1d(theta_cont, k0, niter=50)
    tq = QuantizationResult(values=c0, ids=ids0, quantized=c0[ids0], cost=0.0)
    theta = tq.quantized.copy()
    theta_ids = tq.ids.copy()
    tvals = tq.values.copy()

    W = W_cont.copy()
    weight_ids = np.zeros(0, dtype=np.int64)
    xvals = np.zeros(0, dtype=float)

    best_state = None
    best_obj = np.inf
    stall = 0
    history: List[Dict[str, float]] = []

    for round_idx in range(1, args.full_rounds + 1):
        # theta warm-up / refinement, closer to graph-tool's explicit theta sweeps
        theta_cont = update_theta_continuous(X_train, W, theta, args)
        tq = quantize_theta(
            theta_cont, X_train, W, args,
            prior_scale=0.0 if round_idx <= args.theta_warmup_rounds else 1.0,
            min_k=2 if round_idx <= args.theta_warmup_rounds and args.max_theta_cats >= 2 else 1,
        )
        theta = tq.quantized.copy()
        theta_ids = tq.ids.copy()
        tvals = tq.values.copy()
        theta_cont = theta.copy()

        # sparse support / weight updates on explicit graph W
        W_cont = propose_edge_updates(X_train, W, theta, b, args)

        # quantize active edge weights into x categories
        W, weight_ids, xvals, _, _ = quantize_weights(W_cont, X_train, theta, args)
        W_cont = W.copy()

        # occasional block reassignment, using current sparse support, not replacing W
        if B > 1 and (round_idx % args.reassign_period == 0):
            b = reassign_blocks(X_train, W, b, B, args, seed + 1000 * round_idx + 17 * B)

        obj, ll, edges, active_pairs = full_objective(
            X_train, W, theta, theta_ids, tvals, weight_ids, xvals, b, B, args
        )
        theta_std = float(np.std(theta))
        theta_unique = int(np.unique(np.round(theta, 8)).size)
        rec = {
            "round": float(round_idx),
            "train_obj": float(obj),
            "train_loglik": float(ll),
            "edges": float(edges),
            "active_block_pairs": float(active_pairs),
            "theta_std": float(theta_std),
            "theta_unique": float(theta_unique),
            "x_categories": float(len(xvals)),
            "t_categories": float(len(tvals)),
        }
        history.append(rec)

        if args.verbose:
            print(
                f"    [B={B}] round={round_idx:02d}  obj={obj: .3f}  ll={ll: .3f}  "
                f"E={edges:4d}  active_pairs={active_pairs:3d}  Kx={len(xvals):2d}  Kt={len(tvals):2d}  "
                f"theta_std={theta_std: .5f}"
            )

        if obj < best_obj - args.min_improve:
            best_obj = obj
            stall = 0
            best_state = dict(
                B=B,
                b=b.copy(),
                theta=theta.copy(),
                theta_ids=theta_ids.copy(),
                tvals=tvals.copy(),
                W=W.copy(),
                weight_values=upper_active_entries(W)[2].copy(),
                weight_ids=weight_ids.copy(),
                xvals=xvals.copy(),
                train_loglik=float(ll),
                train_obj=float(obj),
                edges=int(edges),
                active_block_pairs=int(active_pairs),
                theta_std=float(theta_std),
                theta_unique=int(theta_unique),
                best_round=int(round_idx),
                history=list(history),
            )
        else:
            stall += 1

        if stall >= args.stall_rounds:
            break

    assert best_state is not None
    return FitResult(**best_state)


# -----------------------------------------------------------------------------
# JSON helper
# -----------------------------------------------------------------------------


def json_ready(obj):
    if isinstance(obj, dict):
        return {k: json_ready(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_ready(v) for v in obj]
    if isinstance(obj, tuple):
        return [json_ready(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, FitResult):
        return json_ready(obj.__dict__)
    return obj


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    X = load_votes(args.data)
    N, M = X.shape
    folds = make_folds(M, args.folds, args.seed)

    print("=" * 116)
    print("[independent no-graph_tool] MDL+SBM-style Fig. 3(d) helper (explicit sparse graph, quantized x/theta)")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={X.shape}, unique={np.unique(X).tolist()}")
    print(
        f"[params] folds={args.folds}, max_folds={args.max_folds}, seed={args.seed}, "
        f"B_candidates={args.B_candidates}, full_rounds={args.full_rounds}, stall_rounds={args.stall_rounds}, "
        f"reassign_period={args.reassign_period}, top_add={args.top_add}, top_existing={args.top_existing}"
    )
    print("=" * 116)

    fold_results = []
    agg: Dict[str, List[float]] = {}

    for fold_idx, test_cols in enumerate(folds[: args.max_folds]):
        print("-" * 116)
        train_mask = np.ones(M, dtype=bool)
        train_mask[test_cols] = False
        X_train = X[:, train_mask]
        X_test = X[:, test_cols]
        seed_fold = int(args.seed + 1000 * fold_idx)
        print(f"[MDL+SBM] fold {fold_idx + 1}/{args.max_folds}: trainM={X_train.shape[1]}  testM={X_test.shape[1]}  seed={seed_fold}")

        per_B = []
        best_pair = None
        for B in args.B_candidates:
            print(f"  [fold{fold_idx}/B={B}] fitting...")
            fit = fit_for_B(X_train, B, args, seed_fold)
            scores = compute_scores(X_test, X_train, fit.W, fit.theta, args.field_clip)
            rec = {
                "B": int(B),
                "fit": fit,
                "scores": scores,
            }
            per_B.append(rec)
            print(
                f"    [fold{fold_idx}/B={B}] best_round={fit.best_round:02d}  train_obj={fit.train_obj: .3f}  "
                f"train_ll={fit.train_loglik: .3f}  E={fit.edges:4d}  active_pairs={fit.active_block_pairs:3d}  "
                f"heldout_all={scores['explicit_all_sum']: .3f}  heldout_nonzero3={scores['explicit_nonzero_3state_sum']: .3f}"
            )
            if best_pair is None or fit.train_obj < best_pair[0].train_obj:
                best_pair = (fit, scores)

        assert best_pair is not None
        fit, scores = best_pair
        print(
            f"[MDL+SBM] fold {fold_idx + 1} done: raw-all={scores['explicit_all_sum']:.6f}, "
            f"raw-nonzero3={scores['explicit_nonzero_3state_sum']:.6f}, raw-nonzero2={scores['explicit_nonzero_2state_sum']:.6f}, "
            f"per-entry={scores['explicit_all_mean_per_selected']:.6f}, B={fit.B}, E={fit.edges}, active_pairs={fit.active_block_pairs}, "
            f"theta_std={fit.theta_std:.6f}, theta_unique={fit.theta_unique}, Kx={len(fit.xvals)}, Kt={len(fit.tvals)}"
        )

        fold_summary = {
            "fold_index": int(fold_idx),
            "selected_B": int(fit.B),
            "selected_edges": int(fit.edges),
            "selected_active_block_pairs": int(fit.active_block_pairs),
            "selected_train_objective": float(fit.train_obj),
            "selected_train_loglik": float(fit.train_loglik),
            "selected_theta_std": float(fit.theta_std),
            "selected_theta_unique": int(fit.theta_unique),
            "selected_x_categories": int(len(fit.xvals)),
            "selected_t_categories": int(len(fit.tvals)),
            "selected_best_round": int(fit.best_round),
            "scores": scores,
            "fit": fit,
            "per_B": [
                {
                    "B": int(x["B"]),
                    "fit": x["fit"],
                    "scores": x["scores"],
                }
                for x in per_B
            ],
        }
        fold_results.append(fold_summary)

        for k, v in scores.items():
            agg.setdefault(k, []).append(float(v))
        agg.setdefault("selected_B", []).append(float(fit.B))
        agg.setdefault("selected_edges", []).append(float(fit.edges))
        agg.setdefault("selected_active_block_pairs", []).append(float(fit.active_block_pairs))
        agg.setdefault("selected_train_objective", []).append(float(fit.train_obj))
        agg.setdefault("selected_train_loglik", []).append(float(fit.train_loglik))
        agg.setdefault("selected_theta_std", []).append(float(fit.theta_std))
        agg.setdefault("selected_theta_unique", []).append(float(fit.theta_unique))
        agg.setdefault("selected_x_categories", []).append(float(len(fit.xvals)))
        agg.setdefault("selected_t_categories", []).append(float(len(fit.tvals)))
        agg.setdefault("selected_best_round", []).append(float(fit.best_round))

    print("=" * 116)
    print("[done]")

    summary = {
        "meta": {
            "script": os.path.basename(__file__),
            "data": args.data,
            "shape": list(X.shape),
            "params": vars(args),
        },
        "fold_results": fold_results,
        "aggregate": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in agg.items()},
    }

    json_path = os.path.join(args.outdir, "summary_fig3d_mdl_sbm_graphlike_selfcontained.json")
    npz_path = os.path.join(args.outdir, "summary_fig3d_mdl_sbm_graphlike_selfcontained.npz")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_ready(summary), f, ensure_ascii=False, indent=2)
    np.savez_compressed(npz_path, summary=np.array([json.dumps(json_ready(summary), ensure_ascii=False)], dtype=object))

    print(f"[save] json -> {json_path}")
    print(f"[save] npz  -> {npz_path}")
    print("[MDL+SBM] aggregate score paths:")
    for k, stats in summary["aggregate"].items():
        print(f"  {k:48s} = {stats['mean']:.6f} ± {stats['std']:.6f}")


if __name__ == "__main__":
    main()
