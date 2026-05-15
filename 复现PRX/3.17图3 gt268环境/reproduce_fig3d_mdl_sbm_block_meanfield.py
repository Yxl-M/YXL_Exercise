#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


EPS = 1e-12


@dataclass
class FitResult:
    B: int
    z: np.ndarray
    theta: np.ndarray
    eta: np.ndarray
    omega: np.ndarray
    train_nll: float
    train_obj: float
    best_round: int
    active_pairs: int
    theta_std: float
    theta_unique: int
    history: List[Dict[str, float]]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Independent block-mean-field MDL+SBM pseudo-likelihood helper for Fig. 3(d)."
    )
    p.add_argument(
        "--data",
        default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz",
        help="Path to votes_2007_2010_cleaned_N623_M619.npz",
    )
    p.add_argument("--outdir", default="out_fig3d_mdl_sbm_block_meanfield")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--B-candidates", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8, 10])
    p.add_argument("--pca-dim", type=int, default=6)
    p.add_argument("--kmeans-restarts", type=int, default=6)
    p.add_argument("--kmeans-niter", type=int, default=60)

    p.add_argument("--full-rounds", type=int, default=40)
    p.add_argument("--inner-steps", type=int, default=8)
    p.add_argument("--reassign-period", type=int, default=2)
    p.add_argument("--stall-rounds", type=int, default=8)
    p.add_argument("--min-improve", type=float, default=1e-3)

    p.add_argument("--lr-theta", type=float, default=1.5)
    p.add_argument("--lr-eta", type=float, default=1.5)
    p.add_argument("--lr-omega", type=float, default=2.0)
    p.add_argument("--reg-theta", type=float, default=1e-3)
    p.add_argument("--reg-eta", type=float, default=1e-3)
    p.add_argument("--reg-omega", type=float, default=5e-3)
    p.add_argument("--l1-omega", type=float, default=1e-3)
    p.add_argument("--ridge-init", type=float, default=1e-1)

    p.add_argument("--field-clip", type=float, default=6.0)
    p.add_argument("--eta-clip", type=float, default=6.0)
    p.add_argument("--theta-clip", type=float, default=4.0)
    p.add_argument("--omega-clip", type=float, default=3.0)
    p.add_argument("--min-block-size", type=int, default=8)
    p.add_argument("--active-threshold", type=float, default=5e-3)

    p.add_argument("--assignment-local-penalty", type=float, default=0.10)
    p.add_argument("--assignment-mdl-penalty", type=float, default=1.0)
    p.add_argument("--balance-penalty", type=float, default=0.02)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def load_votes(path: str) -> np.ndarray:
    data = np.load(path)
    if "X" in data:
        X = data["X"]
    else:
        X = data[data.files[0]]
    X = np.asarray(X, dtype=np.int8)
    vals = set(np.unique(X).tolist())
    if not vals.issubset({-1, 0, 1}):
        raise ValueError(f"Unexpected vote values: {sorted(vals)}")
    return X


def make_folds(n_cols: int, folds: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n_cols)
    rng.shuffle(idx)
    return [arr.astype(np.int64) for arr in np.array_split(idx, folds)]


def safe_log(x: np.ndarray) -> np.ndarray:
    return np.log(np.clip(x, EPS, None))


def standardize_columns(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    mu = A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return (A - mu) / sd


def build_row_features(X: np.ndarray, pca_dim: int) -> np.ndarray:
    Xf = X.astype(float)
    pos = (Xf == 1).mean(axis=1)
    neg = (Xf == -1).mean(axis=1)
    zer = (Xf == 0).mean(axis=1)
    mean = Xf.mean(axis=1)
    std = Xf.std(axis=1)
    nonzero = 1.0 - zer
    feats = [mean, std, pos, neg, zer, nonzero]

    k = min(pca_dim, min(X.shape) - 1)
    if k > 0:
        Xc = Xf - Xf.mean(axis=1, keepdims=True)
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        pcs = U[:, :k] * S[:k]
        for j in range(k):
            feats.append(pcs[:, j])
    F = np.column_stack(feats)
    return standardize_columns(F)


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
    best_labels = None
    best_inertia = np.inf
    n = X.shape[0]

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


def empirical_theta_eta(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pos = (X == 1).mean(axis=1)
    neg = (X == -1).mean(axis=1)
    zer = (X == 0).mean(axis=1)
    pos = np.clip(pos, EPS, None)
    neg = np.clip(neg, EPS, None)
    zer = np.clip(zer, EPS, None)
    theta = 0.5 * np.log(pos / neg)
    eta = np.log(zer / np.sqrt(pos * neg))
    return theta.astype(float), eta.astype(float)


def build_block_sums_counts(X: np.ndarray, z: np.ndarray, B: int) -> Tuple[np.ndarray, np.ndarray]:
    T = X.shape[1]
    sums = np.zeros((B, T), dtype=float)
    counts = np.zeros(B, dtype=np.int64)
    for b in range(B):
        idx = (z == b)
        counts[b] = int(idx.sum())
        if counts[b] > 0:
            sums[b] = X[idx].sum(axis=0)
    return sums, counts


def build_block_mean_features(X: np.ndarray, z: np.ndarray, B: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    N, T = X.shape
    sums, counts = build_block_sums_counts(X, z, B)
    means = np.zeros((B, T), dtype=float)
    good = counts > 0
    means[good] = sums[good] / counts[good, None]
    M = np.broadcast_to(means.T[None, :, :], (N, T, B)).copy()
    for b in range(B):
        idx = np.where(z == b)[0]
        c = counts[b]
        if c <= 1:
            if idx.size > 0:
                M[idx, :, b] = 0.0
        else:
            M[idx, :, b] = (sums[b][None, :] - X[idx].astype(float)) / float(c - 1)
    return M, sums, counts


def local_features_for_node(
    Xi: np.ndarray,
    old_block: int,
    sums: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    B, T = sums.shape
    means = np.zeros((B, T), dtype=float)
    good = counts > 0
    means[good] = sums[good] / counts[good, None]
    if counts[old_block] <= 1:
        means[old_block] = 0.0
    else:
        means[old_block] = (sums[old_block] - Xi.astype(float)) / float(counts[old_block] - 1)
    return means.T  # (T, B)


def compute_u(theta: np.ndarray, omega: np.ndarray, z: np.ndarray, M: np.ndarray, field_clip: float) -> np.ndarray:
    u = theta[:, None] + np.einsum("nb,ntb->nt", omega[z], M)
    return np.clip(u, -field_clip, field_clip)


def three_state_log_probs(u: np.ndarray, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    a_plus = u
    a_zero = eta
    a_minus = -u
    m = np.maximum(np.maximum(a_plus, a_zero), a_minus)
    z = np.exp(a_plus - m) + np.exp(a_zero - m) + np.exp(a_minus - m)
    logz = np.log(z)
    lp_plus = a_plus - m - logz
    lp_zero = a_zero - m - logz
    lp_minus = a_minus - m - logz
    return lp_plus, lp_zero, lp_minus


def pseudo_likelihood_stats(X: np.ndarray, u: np.ndarray, eta_vec: np.ndarray):
    eta = eta_vec[:, None]
    eta = np.broadcast_to(np.clip(eta, -30.0, 30.0), X.shape)
    lp_plus, lp_zero, lp_minus = three_state_log_probs(u, eta)
    mask_p = (X == 1)
    mask_0 = (X == 0)
    mask_m = (X == -1)

    nll = -(
        lp_plus[mask_p].sum() +
        lp_zero[mask_0].sum() +
        lp_minus[mask_m].sum()
    )

    p_plus = np.exp(lp_plus)
    p_zero = np.exp(lp_zero)
    p_minus = np.exp(lp_minus)

    d_u = (p_plus - p_minus) - X.astype(float)
    d_eta = p_zero - mask_0.astype(float)
    return nll, d_u, d_eta, (lp_plus, lp_zero, lp_minus), (p_plus, p_zero, p_minus)


def soft_threshold(x: np.ndarray, lam: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - lam, 0.0)


def ridge_initialize_omega(
    X: np.ndarray,
    z: np.ndarray,
    B: int,
    theta: np.ndarray,
    ridge: float,
    omega_clip: float,
) -> np.ndarray:
    M, _, _ = build_block_mean_features(X, z, B)
    omega = np.zeros((B, B), dtype=float)
    for a in range(B):
        idx = np.where(z == a)[0]
        if idx.size == 0:
            continue
        Phi = M[idx].reshape(-1, B)
        y = (X[idx].astype(float) - theta[idx, None]).reshape(-1)
        A = Phi.T @ Phi + ridge * np.eye(B)
        b = Phi.T @ y
        try:
            omega[a] = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            omega[a] = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.clip(omega, -omega_clip, omega_clip)


def train_objective(
    train_nll: float,
    N: int,
    T: int,
    B: int,
    active_pairs: int,
    assignment_mdl_penalty: float,
) -> float:
    nobs = max(N * T, 2)
    df = 2 * N + active_pairs
    bic_like = 0.5 * df * math.log(nobs)
    assign_code = assignment_mdl_penalty * N * math.log(max(B, 2))
    return float(train_nll + bic_like + assign_code)


def reassign_blocks(
    X: np.ndarray,
    z: np.ndarray,
    theta: np.ndarray,
    eta: np.ndarray,
    omega: np.ndarray,
    B: int,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, int]:
    z = z.copy()
    sums, counts = build_block_sums_counts(X, z, B)
    order = rng.permutation(X.shape[0])
    changed = 0

    for i in order:
        old = int(z[i])
        Xi = X[i]
        feat = local_features_for_node(Xi, old, sums, counts)  # (T, B)
        old_cost = None
        best_cost = np.inf
        best_block = old

        for a in range(B):
            if a != old and counts[old] <= args.min_block_size:
                continue
            if a != old and counts[a] == 0:
                continue

            u = np.clip(theta[i] + feat @ omega[a], -args.field_clip, args.field_clip)
            lp_p, lp_0, lp_m = three_state_log_probs(u[None, :], np.array([[eta[i]]]))
            local_nll = -(
                lp_p[0, Xi == 1].sum() +
                lp_0[0, Xi == 0].sum() +
                lp_m[0, Xi == -1].sum()
            )
            local_nll += args.assignment_local_penalty * math.log(counts[a] + 1.0)
            local_nll += args.balance_penalty * abs((counts[a] + (a != old)) - X.shape[0] / max(B, 1))

            if a == old:
                old_cost = local_nll
            if local_nll < best_cost:
                best_cost = local_nll
                best_block = a

        if old_cost is None:
            old_cost = best_cost

        if best_block != old and best_cost + 1e-12 < old_cost:
            sums[old] -= Xi.astype(float)
            counts[old] -= 1
            sums[best_block] += Xi.astype(float)
            counts[best_block] += 1
            z[i] = best_block
            changed += 1

    return z, changed


def fit_for_B(
    X_train: np.ndarray,
    B: int,
    args: argparse.Namespace,
    seed: int,
) -> FitResult:
    N, T = X_train.shape
    rng = np.random.default_rng(seed + 1009 * B)

    features = build_row_features(X_train, args.pca_dim)
    z = run_kmeans(features, B, args.kmeans_niter, args.kmeans_restarts, seed + 17 * B)
    theta, eta = empirical_theta_eta(X_train)
    theta = np.clip(theta, -args.theta_clip, args.theta_clip)
    eta = np.clip(eta, -args.eta_clip, args.eta_clip)
    omega = ridge_initialize_omega(X_train, z, B, theta, args.ridge_init, args.omega_clip)

    best = None
    history: List[Dict[str, float]] = []
    stall = 0

    for round_idx in range(1, args.full_rounds + 1):
        M, _, _ = build_block_mean_features(X_train, z, B)
        for _ in range(args.inner_steps):
            u = compute_u(theta, omega, z, M, args.field_clip)
            nll, d_u, d_eta, _, _ = pseudo_likelihood_stats(X_train, u, eta)
            scale = 1.0 / float(N * T)

            g_theta = d_u.sum(axis=1) * scale + args.reg_theta * theta
            g_eta = d_eta.sum(axis=1) * scale + args.reg_eta * eta
            theta -= args.lr_theta * g_theta
            eta -= args.lr_eta * g_eta

            g_omega = np.zeros_like(omega)
            for a in range(B):
                idx = np.where(z == a)[0]
                if idx.size == 0:
                    continue
                g_omega[a] = np.einsum("it,itb->b", d_u[idx], M[idx]) * scale
            g_omega += args.reg_omega * omega
            omega -= args.lr_omega * g_omega
            omega = soft_threshold(omega, args.lr_omega * args.l1_omega)

            theta = np.clip(theta, -args.theta_clip, args.theta_clip)
            eta = np.clip(eta, -args.eta_clip, args.eta_clip)
            omega = np.clip(omega, -args.omega_clip, args.omega_clip)

        if (round_idx % args.reassign_period) == 0:
            z, _ = reassign_blocks(X_train, z, theta, eta, omega, B, args, rng)

        M, _, _ = build_block_mean_features(X_train, z, B)
        u = compute_u(theta, omega, z, M, args.field_clip)
        train_nll, _, _, _, _ = pseudo_likelihood_stats(X_train, u, eta)
        active_pairs = int((np.abs(omega) > args.active_threshold).sum())
        train_obj = train_objective(
            train_nll=train_nll,
            N=N,
            T=T,
            B=B,
            active_pairs=active_pairs,
            assignment_mdl_penalty=args.assignment_mdl_penalty,
        )
        theta_unique = int(np.unique(np.round(theta, 8)).size)
        theta_std = float(np.std(theta))

        rec = {
            "round": round_idx,
            "train_nll": float(train_nll),
            "train_obj": float(train_obj),
            "active_pairs": int(active_pairs),
            "theta_std": theta_std,
            "theta_unique": theta_unique,
        }
        history.append(rec)

        improved = best is None or train_obj < best["train_obj"] - args.min_improve
        if improved:
            best = {
                "round": round_idx,
                "z": z.copy(),
                "theta": theta.copy(),
                "eta": eta.copy(),
                "omega": omega.copy(),
                "train_nll": float(train_nll),
                "train_obj": float(train_obj),
                "active_pairs": int(active_pairs),
                "theta_std": theta_std,
                "theta_unique": theta_unique,
            }
            stall = 0
        else:
            stall += 1

        if args.verbose:
            print(
                f"    [B={B}] round={round_idx:02d}  obj={train_obj: .3f}  nll={train_nll: .3f}  "
                f"active_pairs={active_pairs:2d}  theta_std={theta_std: .4f}"
            )
        if stall >= args.stall_rounds:
            break

    assert best is not None
    return FitResult(
        B=B,
        z=best["z"],
        theta=best["theta"],
        eta=best["eta"],
        omega=best["omega"],
        train_nll=best["train_nll"],
        train_obj=best["train_obj"],
        best_round=best["round"],
        active_pairs=best["active_pairs"],
        theta_std=best["theta_std"],
        theta_unique=best["theta_unique"],
        history=history,
    )


def select_log_probs(X: np.ndarray, lp_plus: np.ndarray, lp_zero: np.ndarray, lp_minus: np.ndarray) -> np.ndarray:
    out = np.empty_like(lp_plus)
    mask_p = (X == 1)
    mask_0 = (X == 0)
    mask_m = (X == -1)
    out[mask_p] = lp_plus[mask_p]
    out[mask_0] = lp_zero[mask_0]
    out[mask_m] = lp_minus[mask_m]
    return out


def compute_scores(
    X_test: np.ndarray,
    X_train: np.ndarray,
    z: np.ndarray,
    theta: np.ndarray,
    eta: np.ndarray,
    omega: np.ndarray,
    field_clip: float,
) -> Dict[str, float]:
    N, Tt = X_test.shape
    B = omega.shape[0]

    M_test, _, _ = build_block_mean_features(X_test, z, B)
    u = compute_u(theta, omega, z, M_test, field_clip)
    lp_plus, lp_zero, lp_minus = three_state_log_probs(u, eta[:, None])
    lp_all = select_log_probs(X_test, lp_plus, lp_zero, lp_minus)

    mask_nonzero = (X_test != 0)
    n_all = int(X_test.size)
    n_nonzero = int(mask_nonzero.sum())
    n_pos = int((X_test == 1).sum())
    n_neg = int((X_test == -1).sum())

    scores: Dict[str, float] = {
        "counts_all": float(n_all),
        "counts_nonzero": float(n_nonzero),
        "counts_pos": float(n_pos),
        "counts_neg": float(n_neg),
        "explicit_all_sum": float(lp_all.sum()),
        "explicit_nonzero_3state_sum": float(lp_all[mask_nonzero].sum()),
    }

    p_plus = np.exp(lp_plus)
    p_minus = np.exp(lp_minus)
    p_nonzero = np.clip(p_plus + p_minus, EPS, None)
    pp_cond = p_plus / p_nonzero
    pm_cond = p_minus / p_nonzero
    lp_nonzero2 = np.zeros_like(lp_all)
    lp_nonzero2[X_test == 1] = safe_log(pp_cond[X_test == 1])
    lp_nonzero2[X_test == -1] = safe_log(pm_cond[X_test == -1])
    scores["explicit_nonzero_2state_sum"] = float(lp_nonzero2[mask_nonzero].sum())

    scores["explicit_all_mean_per_selected"] = float(scores["explicit_all_sum"] / max(n_all, 1))
    scores["explicit_nonzero_3state_mean_per_selected"] = float(scores["explicit_nonzero_3state_sum"] / max(n_nonzero, 1))
    scores["explicit_nonzero_2state_mean_per_selected"] = float(scores["explicit_nonzero_2state_sum"] / max(n_nonzero, 1))
    scores["explicit_all_mean_over_columns"] = float(scores["explicit_all_sum"] / max(Tt, 1))
    scores["explicit_nonzero_3state_mean_over_columns"] = float(scores["explicit_nonzero_3state_sum"] / max(Tt, 1))
    scores["explicit_nonzero_2state_mean_over_columns"] = float(scores["explicit_nonzero_2state_sum"] / max(Tt, 1))

    # uniform baselines
    scores["baseline_uniform_all_sum"] = float(n_all * math.log(1.0 / 3.0))
    scores["baseline_uniform_nonzero_3state_sum"] = float(n_nonzero * math.log(1.0 / 3.0))
    scores["baseline_uniform_nonzero_2state_sum"] = float(n_nonzero * math.log(1.0 / 2.0))

    # row-independent empirical baseline from training split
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

    # theta-only baseline: same three-state node biases, no interactions
    u0 = np.broadcast_to(np.clip(theta[:, None], -field_clip, field_clip), X_test.shape)
    eta0 = np.broadcast_to(eta[:, None], X_test.shape)
    lp_p0, lp_00, lp_m0 = three_state_log_probs(u0, eta0)
    lp_theta_only = select_log_probs(X_test, lp_p0, lp_00, lp_m0)
    scores["baseline_theta_only_all_sum"] = float(lp_theta_only.sum())
    scores["baseline_theta_only_nonzero_sum"] = float(lp_theta_only[mask_nonzero].sum())

    scores["delta_all_minus_uniform_all"] = float(scores["explicit_all_sum"] - scores["baseline_uniform_all_sum"])
    scores["delta_all_minus_independent_row"] = float(scores["explicit_all_sum"] - scores["baseline_independent_row_sum"])
    scores["delta_all_minus_theta_only"] = float(scores["explicit_all_sum"] - scores["baseline_theta_only_all_sum"])
    scores["delta_nonzero_3state_minus_uniform_nonzero_3state"] = float(
        scores["explicit_nonzero_3state_sum"] - scores["baseline_uniform_nonzero_3state_sum"]
    )
    scores["delta_nonzero_2state_minus_uniform_nonzero_2state"] = float(
        scores["explicit_nonzero_2state_sum"] - scores["baseline_uniform_nonzero_2state_sum"]
    )
    scores["delta_nonzero_3state_minus_theta_only_nonzero"] = float(
        scores["explicit_nonzero_3state_sum"] - scores["baseline_theta_only_nonzero_sum"]
    )
    return scores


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
    return obj


def main() -> None:
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    X = load_votes(args.data)
    N, M = X.shape
    folds = make_folds(M, args.folds, args.seed)

    print("=" * 108)
    print("[independent no-graph_tool] MDL+SBM-inspired Fig. 3(d) helper (block mean-field revision)")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={X.shape}, unique={np.unique(X).tolist()}")
    print(
        f"[params] folds={args.folds}, max_folds={args.max_folds}, seed={args.seed}, "
        f"B_candidates={args.B_candidates}, full_rounds={args.full_rounds}, stall_rounds={args.stall_rounds}, "
        f"reassign_period={args.reassign_period}, field_clip={args.field_clip}"
    )
    print("=" * 108)

    fold_results = []
    agg: Dict[str, List[float]] = {}

    for fold_idx, test_cols in enumerate(folds[: args.max_folds]):
        print("-" * 108)
        train_mask = np.ones(M, dtype=bool)
        train_mask[test_cols] = False
        X_train = X[:, train_mask]
        X_test = X[:, test_cols]
        print(f"[MDL+SBM] fold {fold_idx + 1}/{args.max_folds}: trainM={X_train.shape[1]}  testM={X_test.shape[1]}  seed={args.seed}")

        per_B = []
        best_fit = None

        for B in args.B_candidates:
            print(f"  [fold{fold_idx}/B={B}] fitting...")
            fit = fit_for_B(X_train, B, args, args.seed + 101 * fold_idx)
            scores_B = compute_scores(
                X_test=X_test,
                X_train=X_train,
                z=fit.z,
                theta=fit.theta,
                eta=fit.eta,
                omega=fit.omega,
                field_clip=args.field_clip,
            )
            rec = {
                "B": B,
                "train_nll": fit.train_nll,
                "train_obj": fit.train_obj,
                "best_round": fit.best_round,
                "active_pairs": fit.active_pairs,
                "theta_std": fit.theta_std,
                "theta_unique": fit.theta_unique,
                "scores": scores_B,
                "history": fit.history,
            }
            per_B.append(rec)
            print(
                f"    [fold{fold_idx}/B={B}] best_round={fit.best_round:02d}  train_obj={fit.train_obj: .3f}  "
                f"train_nll={fit.train_nll: .3f}  active_pairs={fit.active_pairs:2d}  "
                f"heldout_all={scores_B['explicit_all_sum']: .3f}  heldout_nonzero3={scores_B['explicit_nonzero_3state_sum']: .3f}"
            )
            if best_fit is None or fit.train_obj < best_fit[0].train_obj:
                best_fit = (fit, scores_B)

        assert best_fit is not None
        fit, scores = best_fit
        print(
            f"[MDL+SBM] fold {fold_idx + 1} done: raw-all={scores['explicit_all_sum']:.6f}, "
            f"raw-nonzero3={scores['explicit_nonzero_3state_sum']:.6f}, raw-nonzero2={scores['explicit_nonzero_2state_sum']:.6f}, "
            f"per-entry={scores['explicit_all_mean_per_selected']:.6f}, B={fit.B}, active_pairs={fit.active_pairs}, "
            f"theta_std={fit.theta_std:.6f}, theta_unique={fit.theta_unique}"
        )

        fold_summary = {
            "fold_index": fold_idx,
            "selected_B": fit.B,
            "selected_active_pairs": fit.active_pairs,
            "selected_train_objective": fit.train_obj,
            "selected_train_nll": fit.train_nll,
            "selected_theta_std": fit.theta_std,
            "selected_theta_unique": fit.theta_unique,
            "selected_best_round": fit.best_round,
            "scores": scores,
            "per_B": per_B,
        }
        fold_results.append(fold_summary)

        for k, v in scores.items():
            agg.setdefault(k, []).append(float(v))
        agg.setdefault("selected_B", []).append(float(fit.B))
        agg.setdefault("selected_active_pairs", []).append(float(fit.active_pairs))
        agg.setdefault("selected_train_objective", []).append(float(fit.train_obj))
        agg.setdefault("selected_train_nll", []).append(float(fit.train_nll))
        agg.setdefault("selected_theta_std", []).append(float(fit.theta_std))
        agg.setdefault("selected_theta_unique", []).append(float(fit.theta_unique))
        agg.setdefault("selected_best_round", []).append(float(fit.best_round))

    print("=" * 108)
    print("[done]")

    summary = {
        "meta": {
            "script": os.path.basename(__file__),
            "data": args.data,
            "shape": list(X.shape),
            "params": vars(args),
        },
        "fold_results": fold_results,
        "aggregate": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for k, v in agg.items()
        },
    }

    json_path = os.path.join(args.outdir, "summary_fig3d_mdl_sbm_block_meanfield.json")
    npz_path = os.path.join(args.outdir, "summary_fig3d_mdl_sbm_block_meanfield.npz")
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
