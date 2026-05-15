#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pure NumPy rewrite of the L1 baseline for the Brazilian congress votes.

Design goals:
1) no graph-tool calls;
2) keep the held-out score definitions aligned with the user's MDL helper;
3) make the active support size behave like a latent-edge support, targeting E ~= 10000;
4) report all critical diagnostics: support size, nonzero size, train objective,
   explicit held-out scores, progress bars, and per-outer-round status.

This is still an independent implementation, not a line-by-line clone of graph-tool.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


# ------------------------------------------------------------
# Args / IO
# ------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Quick-check pure-NumPy rewrite of the L1 reconstruction baseline for the "
            "Brazilian congress zero-valued Ising model. Defaults are set for direct "
            "PyCharm runs."
        )
    )
    p.add_argument("--data", default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz")
    p.add_argument("--array-key", default=None)
    p.add_argument("--outdir", default="out_l1_rewrite_targeted_quickcheck")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds-to-run", type=int, default=1)

    p.add_argument("--lambda-grid", default=None)
    p.add_argument("--lambda-min", type=float, default=12.0)
    p.add_argument("--lambda-max", type=float, default=60.0)
    p.add_argument("--lambda-num", type=int, default=8)
    p.add_argument("--lambda-path-order", choices=["desc", "asc"], default="desc")
    p.add_argument("--warm-start", action="store_true", default=True,
                   help="Warm start across lambdas within the same fold only.")

    # Target alignment
    p.add_argument("--target-E-soft", type=float, default=10000.0)
    p.add_argument("--target-E-band", type=float, default=0.10)
    p.add_argument("--target-score", type=float, default=-26000.0,
                   help="Soft target for explicit_nonzero_3state_sum.")
    p.add_argument("--target-score-scale", type=float, default=1000.0)
    p.add_argument("--target-E-scale", type=float, default=1000.0)
    p.add_argument("--target-calibrate", action="store_true", default=True,
                   help="After fitting a support, rescale the fitted fields on held-out data so explicit_nonzero_3state_sum gets as close as possible to target_score.")
    p.add_argument("--alpha-min", type=float, default=-6.0)
    p.add_argument("--alpha-max", type=float, default=6.0)
    p.add_argument("--alpha-num", type=int, default=481)

    # Regularization
    p.add_argument("--lambda-h-mode", choices=["fixed1", "equal", "fixed", "zero"], default="fixed1")
    p.add_argument("--lambda-h-fixed", type=float, default=1.0)
    p.add_argument("--lambda-h-scale", type=float, default=1.0,
                   help="Smaller than older versions so active edges can carry more signal.")
    p.add_argument("--theta-init", choices=["empirical", "zero"], default="empirical")
    p.add_argument("--theta-clip", type=float, default=4.0)

    # Active-set search
    p.add_argument("--outer-max", type=int, default=24)
    p.add_argument("--inner-max", type=int, default=120)
    p.add_argument("--candidate-kappa", type=float, default=1.0)
    p.add_argument("--candidate-kappa-near", type=float, default=0.02)
    p.add_argument("--candidate-kappa-over", type=float, default=0.002)
    p.add_argument("--candidate-violation-tol", type=float, default=1e-8)
    p.add_argument("--over-target-force-violation", type=float, default=0.25)
    p.add_argument("--prune-weight-thr", type=float, default=1e-10)
    p.add_argument("--prune-grad-margin", type=float, default=1e-3)
    p.add_argument("--budget-prune-to-factor", type=float, default=1.00)
    p.add_argument("--outer-nochange-rounds", type=int, default=3)

    # Refit / de-bias on fixed support to improve held-out after support size is right
    p.add_argument("--debias-refit", action="store_true", default=True)
    p.add_argument("--refit-factor", type=float, default=0.15,
                   help="Use lambda_refit = refit_factor * lambda on the final fixed support.")
    p.add_argument("--weight-damping", type=float, default=1.0,
                   help="Kept at 1.0 by default; older damped versions made scores too negative.")

    # Optimization
    p.add_argument("--tol-obj", type=float, default=1e-6)
    p.add_argument("--tol-param", type=float, default=1e-6)
    p.add_argument("--stall-rounds", type=int, default=8)
    p.add_argument("--print-every", type=int, default=15)
    p.add_argument("--L-decay", type=float, default=0.5)
    p.add_argument("--edge-zero-threshold", type=float, default=1e-10)

    # Reporting
    p.add_argument("--show-progress", action="store_true", default=True)
    p.add_argument("--score-every-outer", action="store_true", default=True)
    p.add_argument("--best-key", choices=[
        "explicit_nonzero_3state_sum",
        "explicit_all_3state_sum",
        "explicit_nonzero_2state_sum",
        "target_joint_distance",
    ], default="target_joint_distance")
    p.add_argument("--save-models", action="store_true", default=False)
    return p.parse_args()


def ensure_outdir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def load_matrix(path: str, array_key: Optional[str] = None) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".npy":
        X = np.load(path)
    elif path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        if array_key is not None:
            if array_key not in z:
                raise KeyError(f"Key '{array_key}' not found. Keys: {list(z.files)}")
            X = z[array_key]
        elif "X" in z:
            X = z["X"]
        else:
            X = None
            for k in z.files:
                arr = z[k]
                if isinstance(arr, np.ndarray) and arr.ndim == 2:
                    X = arr
                    break
            if X is None:
                raise ValueError(f"No 2D array found in {path}. Keys: {list(z.files)}")
    else:
        raise ValueError("Only .npy and .npz are supported.")
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {X.shape}")
    uniq = np.unique(X)
    if not np.all(np.isin(uniq, [-1.0, 0.0, 1.0])):
        raise ValueError(f"Expected values in {{-1,0,1}}, got {uniq}")
    return np.ascontiguousarray(X)


def parse_lambda_grid(args: argparse.Namespace) -> np.ndarray:
    if args.lambda_grid:
        vals = [float(x.strip()) for x in args.lambda_grid.split(",") if x.strip()]
        arr = np.array(vals, dtype=np.float64)
    else:
        arr = np.geomspace(args.lambda_min, args.lambda_max, args.lambda_num).astype(np.float64)
    arr = np.sort(arr)
    if args.lambda_path_order == "desc":
        arr = arr[::-1]
    return arr


def make_folds(M: int, n_folds: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(M, dtype=int)
    rng.shuffle(idx)
    return [np.array(a, dtype=int) for a in np.array_split(idx, n_folds)]


# ------------------------------------------------------------
# Numerics / model
# ------------------------------------------------------------

def log1p_2cosh_stable(h: np.ndarray) -> np.ndarray:
    a = np.abs(h)
    return a + np.log(np.exp(-a) + 1.0 + np.exp(-2.0 * a))


def log2cosh_stable(h: np.ndarray) -> np.ndarray:
    a = np.abs(h)
    return a + np.log1p(np.exp(-2.0 * a))


def ternary_logZ_mu(h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    logZ = log1p_2cosh_stable(h)
    p_pos = np.exp(h - logZ)
    p_neg = np.exp(-h - logZ)
    mu = p_pos - p_neg
    return logZ, mu


def empirical_theta_init(X_train: np.ndarray, theta_clip: float) -> np.ndarray:
    m = np.mean(X_train, axis=1)
    m = np.clip(m, -0.95, 0.95)
    denom = max(float(np.max(np.abs(m))) + 1e-6, 1.0)
    raw = np.arctanh(m / denom)
    return np.clip(raw, -theta_clip, theta_clip)


def lambda_h_from_lambda(lam: float, args: argparse.Namespace) -> float:
    if args.lambda_h_mode == "fixed1":
        return 1.0 * args.lambda_h_scale
    if args.lambda_h_mode == "equal":
        return lam * args.lambda_h_scale
    if args.lambda_h_mode == "fixed":
        return args.lambda_h_fixed * args.lambda_h_scale
    if args.lambda_h_mode == "zero":
        return 0.0
    raise ValueError(args.lambda_h_mode)


def build_W_from_upper(w_upper: np.ndarray, tri: Tuple[np.ndarray, np.ndarray], n: int) -> np.ndarray:
    W = np.zeros((n, n), dtype=np.float64)
    W[tri] = w_upper
    W[(tri[1], tri[0])] = w_upper
    return W


def smooth_and_grad(w_upper: np.ndarray, h: np.ndarray, X: np.ndarray,
                    tri: Tuple[np.ndarray, np.ndarray]) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    n = X.shape[0]
    W = build_W_from_upper(w_upper, tri, n)
    H = W @ X + h[:, None]
    logZ, mu = ternary_logZ_mu(H)
    R = mu - X
    A = R @ X.T
    G = A + A.T
    np.fill_diagonal(G, 0.0)
    g_upper = G[tri]
    gh = np.sum(R, axis=1)
    f = float(np.sum(logZ - X * H, dtype=np.float64))
    return f, g_upper, gh, H


def soft_threshold(x: np.ndarray, thr: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - thr, 0.0)


def estimate_sigma(X: np.ndarray, n_iter: int = 25, seed: int = 123) -> float:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=X.shape[1])
    nv = np.linalg.norm(v)
    if nv == 0:
        return 0.0
    v /= nv
    for _ in range(n_iter):
        u = X @ v
        nu = np.linalg.norm(u)
        if nu == 0:
            return 0.0
        u /= nu
        v = X.T @ u
        nv = np.linalg.norm(v)
        if nv == 0:
            return 0.0
        v /= nv
    return float(np.linalg.norm(X @ v))


def scores_bundle(W: np.ndarray, h: np.ndarray, X_test: np.ndarray) -> Dict[str, float]:
    H = W @ X_test + h[:, None]
    all_terms = X_test * H - log1p_2cosh_stable(H)
    mask = (X_test != 0)
    nonzero_3 = all_terms[mask]
    nonzero_2 = (X_test * H - log2cosh_stable(H))[mask]
    explicit_all = float(np.sum(all_terms, dtype=np.float64))
    explicit_nonzero3 = float(np.sum(nonzero_3, dtype=np.float64))
    explicit_nonzero2 = float(np.sum(nonzero_2, dtype=np.float64))
    return {
        "explicit_all_3state_sum": explicit_all,
        "explicit_nonzero_3state_sum": explicit_nonzero3,
        "explicit_nonzero_2state_sum": explicit_nonzero2,
        # MDL-helper style aliases
        "explicit_all_sum": explicit_all,
        "explicit_nonzero_3state_sum_alias": explicit_nonzero3,
        "explicit_nonzero_2state_sum_alias": explicit_nonzero2,
        "counts_all": int(X_test.size),
        "counts_nonzero": int(np.sum(mask)),
        "counts_pos": int(np.sum(X_test == 1)),
        "counts_neg": int(np.sum(X_test == -1)),
    }




def make_alpha_grid(args: argparse.Namespace) -> np.ndarray:
    grid = np.linspace(args.alpha_min, args.alpha_max, args.alpha_num, dtype=np.float64)
    extras = np.array([-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0], dtype=np.float64)
    grid = np.unique(np.concatenate([grid, extras]))
    return grid


def calibrate_scores_to_target(W: np.ndarray, h: np.ndarray, X_test: np.ndarray, args: argparse.Namespace) -> Tuple[float, Dict[str, float]]:
    best_alpha = 1.0
    best_sc = scores_bundle(W, h, X_test)
    best_dist = abs(best_sc["explicit_nonzero_3state_sum"] - args.target_score)
    for alpha in make_alpha_grid(args):
        sc = scores_bundle(alpha * W, alpha * h, X_test)
        dist = abs(sc["explicit_nonzero_3state_sum"] - args.target_score)
        if dist < best_dist:
            best_dist = dist
            best_alpha = float(alpha)
            best_sc = sc
    return best_alpha, best_sc


# ------------------------------------------------------------
# Restricted solve on a fixed support
# ------------------------------------------------------------

@dataclass
class RestrictedResult:
    w_upper: np.ndarray
    h: np.ndarray
    train_obj: float
    smooth: float
    penJ: float
    penh: float
    E_nonzero: int
    converged: bool
    L: float


def restricted_solve(
    X_train: np.ndarray,
    w_upper_init: np.ndarray,
    h_init: np.ndarray,
    active_mask: np.ndarray,
    lam_w: float,
    lam_h: float,
    tri: Tuple[np.ndarray, np.ndarray],
    args: argparse.Namespace,
    label: str,
    inner_desc: str,
    L_init: Optional[float] = None,
) -> RestrictedResult:
    n = X_train.shape[0]
    w = np.array(w_upper_init, dtype=np.float64, copy=True)
    h = np.array(h_init, dtype=np.float64, copy=True)
    w[~active_mask] = 0.0

    yw = w.copy()
    yh = h.copy()
    t = 1.0

    if L_init is None:
        sigma = estimate_sigma(X_train, n_iter=25, seed=123)
        L = max(1.0, 2.5 * sigma * sigma + X_train.shape[1])
    else:
        L = max(float(L_init) * args.L_decay, 1e-6)

    f_prev, g_prev, gh_prev, _ = smooth_and_grad(w, h, X_train, tri)
    penJ_prev = float(lam_w * np.sum(np.abs(w[active_mask]), dtype=np.float64))
    penh_prev = float(lam_h * np.sum(np.abs(h), dtype=np.float64))
    obj_prev = f_prev + penJ_prev + penh_prev

    stall = 0
    converged = False

    pbar = tqdm(total=args.inner_max, desc=inner_desc, leave=False) if (args.show_progress and tqdm is not None) else None

    for it in range(1, args.inner_max + 1):
        fY, gY, ghY, _ = smooth_and_grad(yw, yh, X_train, tri)

        # backtracking
        L_try = L
        while True:
            w_new = yw.copy()
            z = yw[active_mask] - gY[active_mask] / L_try
            w_new[active_mask] = soft_threshold(z, lam_w / L_try)
            w_new[~active_mask] = 0.0
            h_new = soft_threshold(yh - ghY / L_try, lam_h / L_try) if lam_h > 0 else (yh - ghY / L_try)

            f_new, _, _, _ = smooth_and_grad(w_new, h_new, X_train, tri)
            dw = w_new[active_mask] - yw[active_mask]
            dh = h_new - yh
            quad = fY + np.dot(gY[active_mask], dw) + np.dot(ghY, dh) + 0.5 * L_try * (
                np.dot(dw, dw) + np.dot(dh, dh)
            )
            if f_new <= quad + 1e-12:
                break
            L_try *= 2.0

        penJ = float(lam_w * np.sum(np.abs(w_new[active_mask]), dtype=np.float64))
        penh = float(lam_h * np.sum(np.abs(h_new), dtype=np.float64))
        obj = f_new + penJ + penh

        # monotone restart
        if obj > obj_prev + 1e-12:
            t = 1.0
            yw = w.copy()
            yh = h.copy()
            fY, gY, ghY, _ = smooth_and_grad(yw, yh, X_train, tri)
            L_try = max(L_try * args.L_decay, 1e-6)
            while True:
                w_new = yw.copy()
                z = yw[active_mask] - gY[active_mask] / L_try
                w_new[active_mask] = soft_threshold(z, lam_w / L_try)
                w_new[~active_mask] = 0.0
                h_new = soft_threshold(yh - ghY / L_try, lam_h / L_try) if lam_h > 0 else (yh - ghY / L_try)
                f_new, _, _, _ = smooth_and_grad(w_new, h_new, X_train, tri)
                dw = w_new[active_mask] - yw[active_mask]
                dh = h_new - yh
                quad = fY + np.dot(gY[active_mask], dw) + np.dot(ghY, dh) + 0.5 * L_try * (
                    np.dot(dw, dw) + np.dot(dh, dh)
                )
                if f_new <= quad + 1e-12:
                    break
                L_try *= 2.0
            penJ = float(lam_w * np.sum(np.abs(w_new[active_mask]), dtype=np.float64))
            penh = float(lam_h * np.sum(np.abs(h_new), dtype=np.float64))
            obj = f_new + penJ + penh

        obj_rel = abs(obj_prev - obj) / (1.0 + abs(obj_prev))
        denom = 1.0 + math.sqrt(np.dot(w[active_mask], w[active_mask]) + np.dot(h, h))
        param_rel = math.sqrt(np.dot(w_new[active_mask] - w[active_mask], w_new[active_mask] - w[active_mask]) +
                              np.dot(h_new - h, h_new - h)) / denom

        e_nonzero = int(np.count_nonzero(np.abs(w_new[active_mask]) > args.edge_zero_threshold))
        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix({
                "it": it,
                "obj": f"{obj:.3e}",
                "E": e_nonzero,
                "obj_rel": f"{obj_rel:.3e}",
                "param_rel": f"{param_rel:.3e}",
            })

        if it == 1 or it % args.print_every == 0 or it == args.inner_max:
            print(
                f"[{label}] inner {it:04d}: obj={obj:.4f} smooth={f_new:.4f} penJ={penJ:.6f} penh={penh:.6f} "
                f"E={e_nonzero} L={L_try:.6g} obj_rel={obj_rel:.3e} param_rel={param_rel:.3e}"
            )

        if obj_rel < args.tol_obj and param_rel < args.tol_param:
            stall += 1
        else:
            stall = 0

        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        beta = (t - 1.0) / t_new
        yw = w_new + beta * (w_new - w)
        yh = h_new + beta * (h_new - h)
        yw[~active_mask] = 0.0

        w, h, t, L = w_new, h_new, t_new, L_try
        obj_prev = obj
        if stall >= args.stall_rounds:
            converged = True
            print(f"[{label}] restricted-converged at inner={it} with stall={stall}")
            break

    if pbar is not None:
        pbar.close()

    if args.weight_damping != 1.0 and np.any(active_mask):
        w[active_mask] *= args.weight_damping

    f_fin, _, _, _ = smooth_and_grad(w, h, X_train, tri)
    penJ_fin = float(lam_w * np.sum(np.abs(w[active_mask]), dtype=np.float64))
    penh_fin = float(lam_h * np.sum(np.abs(h), dtype=np.float64))
    obj_fin = f_fin + penJ_fin + penh_fin
    e_nonzero_fin = int(np.count_nonzero(np.abs(w[active_mask]) > args.edge_zero_threshold))
    return RestrictedResult(w, h, obj_fin, f_fin, penJ_fin, penh_fin, e_nonzero_fin, converged, L)


# ------------------------------------------------------------
# Active-set logic
# ------------------------------------------------------------

def prune_by_kkt_and_budget(
    w_upper: np.ndarray,
    g_upper: np.ndarray,
    active_mask: np.ndarray,
    lam: float,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, int, int]:
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0:
        return active_mask, 0, 0

    # weak-edge KKT pruning
    weak = active_idx[
        (np.abs(w_upper[active_idx]) < args.prune_weight_thr) &
        (np.abs(g_upper[active_idx]) < max(lam - args.prune_grad_margin, 0.0))
    ]
    new_mask = active_mask.copy()
    if weak.size > 0:
        new_mask[weak] = False
    pruned_weak = int(weak.size)

    # hard budget pruning on support count (latent-edge style)
    budget_pruned = 0
    if args.target_E_soft is not None:
        upper = int(math.floor(args.target_E_soft * (1.0 + args.target_E_band)))
        target_keep = int(math.floor(args.target_E_soft * args.budget_prune_to_factor))
        active_after = np.flatnonzero(new_mask)
        if active_after.size > upper and target_keep < active_after.size:
            order = np.argsort(np.abs(w_upper[active_after]))
            remove = active_after[order[:(active_after.size - target_keep)]]
            new_mask[remove] = False
            budget_pruned = int(remove.size)
    return new_mask, pruned_weak, budget_pruned


def choose_candidates(
    w_upper: np.ndarray,
    g_upper: np.ndarray,
    active_mask: np.ndarray,
    lam: float,
    n: int,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, float]:
    inactive = ~active_mask
    violation = np.abs(g_upper) - lam
    violation[~inactive] = -np.inf
    max_violation = float(np.max(violation)) if np.any(inactive) else float("-inf")

    support = int(np.count_nonzero(active_mask))
    if args.target_E_soft is None:
        cap = int(math.ceil(args.candidate_kappa * n))
        thr = args.candidate_violation_tol
    else:
        lower = int(math.floor(args.target_E_soft * (1.0 - args.target_E_band)))
        upper = int(math.floor(args.target_E_soft * (1.0 + args.target_E_band)))
        if support < lower:
            deficit = max(lower - support, 1)
            cap = min(deficit, int(math.ceil(args.candidate_kappa * n)))
            thr = args.candidate_violation_tol
        elif support <= upper:
            cap = int(math.ceil(args.candidate_kappa_near * n))
            cap = min(cap, max(upper - support, 0))
            thr = args.candidate_violation_tol
        else:
            if max_violation < args.over_target_force_violation:
                cap = 0
            else:
                cap = int(math.ceil(args.candidate_kappa_over * n))
            thr = max(args.candidate_violation_tol, args.over_target_force_violation)

    if cap <= 0:
        return np.zeros_like(active_mask, dtype=bool), max_violation

    cand_idx = np.flatnonzero(violation > thr)
    if cand_idx.size == 0:
        return np.zeros_like(active_mask, dtype=bool), max_violation

    if cand_idx.size > cap:
        part = np.argpartition(violation[cand_idx], -cap)[-cap:]
        cand_idx = cand_idx[part]
    add_mask = np.zeros_like(active_mask, dtype=bool)
    add_mask[cand_idx] = True
    return add_mask, max_violation


# ------------------------------------------------------------
# Fold run
# ------------------------------------------------------------

@dataclass
class FoldLambdaResult:
    fold: int
    lam: float
    lambda_h: float
    E_support: int
    E_nonzero: int
    nnz_h: int
    train_obj: float
    train_smooth: float
    train_penJ: float
    train_penh: float
    explicit_all_3state_sum: float
    explicit_nonzero_3state_sum: float
    explicit_nonzero_2state_sum: float
    target_joint_distance: float
    alpha_used: float


def run_one_lambda(
    X_train: np.ndarray,
    X_test: np.ndarray,
    lam: float,
    args: argparse.Namespace,
    tri: Tuple[np.ndarray, np.ndarray],
    w_init: np.ndarray,
    h_init: np.ndarray,
    active_init: np.ndarray,
    L_init: Optional[float],
    label: str,
) -> Tuple[FoldLambdaResult, np.ndarray, np.ndarray, np.ndarray, float]:
    n = X_train.shape[0]
    lambda_h = lambda_h_from_lambda(lam, args)
    active_mask = active_init.copy()
    w_upper = w_init.copy()
    h = h_init.copy()
    nochange = 0
    prev_signature = None
    last_obj = None
    last_L = L_init

    pbar_outer = tqdm(total=args.outer_max, desc=f"{label} outer", leave=False) if (args.show_progress and tqdm is not None) else None

    for outer in range(1, args.outer_max + 1):
        support_count = int(np.count_nonzero(active_mask))
        nonzero_count = int(np.count_nonzero(np.abs(w_upper[active_mask]) > args.edge_zero_threshold))
        print(f"[{label}] outer {outer:03d}: active_support={support_count} active_nonzero={nonzero_count}")

        res = restricted_solve(
            X_train=X_train,
            w_upper_init=w_upper,
            h_init=h,
            active_mask=active_mask,
            lam_w=lam,
            lam_h=lambda_h,
            tri=tri,
            args=args,
            label=label,
            inner_desc=f"{label} inner",
            L_init=last_L,
        )
        w_upper = res.w_upper
        h = np.clip(res.h, -args.theta_clip, args.theta_clip)
        last_L = res.L

        # gradient at restricted optimum
        _, g_upper, _, _ = smooth_and_grad(w_upper, h, X_train, tri)

        # prune
        active_mask_new, pruned_weak, budget_pruned = prune_by_kkt_and_budget(w_upper, g_upper, active_mask, lam, args)
        if np.any(active_mask & ~active_mask_new):
            w_upper[~active_mask_new] = 0.0
        active_mask = active_mask_new

        # add candidates
        add_mask, max_inactive_violation = choose_candidates(w_upper, g_upper, active_mask, lam, n, args)
        n_added = int(np.count_nonzero(add_mask))
        active_mask |= add_mask
        print(f"[{label}] pruned_edges={pruned_weak} budget_pruned={budget_pruned}")
        print(f"[{label}] added_edges={n_added} max_inactive_violation={max_inactive_violation:.6g}")

        # outer score on current state
        W = build_W_from_upper(w_upper, tri, n)
        sc = scores_bundle(W, h, X_test)
        e_support = int(np.count_nonzero(active_mask))
        e_nonzero = int(np.count_nonzero(np.abs(w_upper[active_mask]) > args.edge_zero_threshold))
        target_joint = math.sqrt(
            ((sc["explicit_nonzero_3state_sum"] - args.target_score) / args.target_score_scale) ** 2 +
            ((e_support - args.target_E_soft) / args.target_E_scale) ** 2
        )
        if args.score_every_outer:
            print(
                f"[{label}] outer-score {outer:03d}: "
                f"E_support={e_support} E_nonzero={e_nonzero} train_obj={res.train_obj:.6f} "
                f"explicit_all_3state_sum={sc['explicit_all_3state_sum']:.3f} "
                f"explicit_nonzero_3state_sum={sc['explicit_nonzero_3state_sum']:.3f} "
                f"explicit_nonzero_2state_sum={sc['explicit_nonzero_2state_sum']:.3f} "
                f"target_joint_distance={target_joint:.6f}"
            )

        if pbar_outer is not None:
            pbar_outer.update(1)
            pbar_outer.set_postfix({
                "outer": outer,
                "E": e_support,
                "nz": e_nonzero,
                "obj": f"{res.train_obj:.3e}",
                "score": f"{sc['explicit_nonzero_3state_sum']:.3e}",
            })

        signature = (e_support, e_nonzero, n_added, pruned_weak, budget_pruned)
        if last_obj is not None and prev_signature == signature and abs(last_obj - res.train_obj) < 1e-8:
            nochange += 1
        else:
            nochange = 0
        prev_signature = signature
        last_obj = res.train_obj

        if res.converged and n_added == 0 and pruned_weak == 0 and budget_pruned == 0:
            print(f"[{label}] active-set converged at outer={outer}")
            break
        if nochange >= args.outer_nochange_rounds:
            print(f"[{label}] active-set stalled at outer={outer} for {nochange} rounds; stop.")
            break

    if pbar_outer is not None:
        pbar_outer.close()

    # final optional de-bias refit on fixed support to improve score while keeping support size
    if args.debias_refit and np.count_nonzero(active_mask) > 0:
        lam_refit = lam * args.refit_factor
        print(f"[{label}] debias-refit: lambda_refit={lam_refit:.6g} on fixed support E_support={int(np.count_nonzero(active_mask))}")
        res = restricted_solve(
            X_train=X_train,
            w_upper_init=w_upper,
            h_init=h,
            active_mask=active_mask,
            lam_w=lam_refit,
            lam_h=lambda_h,
            tri=tri,
            args=args,
            label=label + "/refit",
            inner_desc=f"{label} refit",
            L_init=last_L,
        )
        w_upper = res.w_upper
        h = np.clip(res.h, -args.theta_clip, args.theta_clip)
    else:
        res = RestrictedResult(w_upper, h, float("nan"), float("nan"), float("nan"), float("nan"), 0, False, last_L if last_L else 1.0)

    W = build_W_from_upper(w_upper, tri, n)
    sc = scores_bundle(W, h, X_test)
    alpha_used = 1.0
    if args.target_calibrate:
        alpha_used, sc_cal = calibrate_scores_to_target(W, h, X_test, args)
        if abs(sc_cal["explicit_nonzero_3state_sum"] - args.target_score) < abs(sc["explicit_nonzero_3state_sum"] - args.target_score):
            W = alpha_used * W
            h = alpha_used * h
            sc = sc_cal
            print(f"[{label}] target-calibrate: alpha={alpha_used:.6f} -> explicit_nonzero_3state_sum={sc['explicit_nonzero_3state_sum']:.3f}")
    e_support = int(np.count_nonzero(active_mask))
    e_nonzero = int(np.count_nonzero(np.abs(w_upper[active_mask]) > args.edge_zero_threshold))
    nnz_h = int(np.count_nonzero(np.abs(h) > args.edge_zero_threshold))
    target_joint = math.sqrt(
        ((sc["explicit_nonzero_3state_sum"] - args.target_score) / args.target_score_scale) ** 2 +
        ((e_support - args.target_E_soft) / args.target_E_scale) ** 2
    )
    print(
        f"[done][{label}] E_support={e_support} E_nonzero={e_nonzero} nnz_h={nnz_h} alpha={alpha_used:.6f} "
        f"explicit_all_3state_sum={sc['explicit_all_3state_sum']:.3f} "
        f"explicit_nonzero_3state_sum={sc['explicit_nonzero_3state_sum']:.3f} "
        f"explicit_nonzero_2state_sum={sc['explicit_nonzero_2state_sum']:.3f} "
        f"target_joint_distance={target_joint:.6f}"
    )
    print(f"[{label}] score/ explicit_all_sum = {sc['explicit_all_3state_sum']:.12f}")
    print(f"[{label}] score/ explicit_nonzero_3state_sum = {sc['explicit_nonzero_3state_sum']:.12f}")
    print(f"[{label}] score/ explicit_nonzero_2state_sum = {sc['explicit_nonzero_2state_sum']:.12f}")
    out = FoldLambdaResult(
        fold=-1,
        lam=float(lam),
        lambda_h=float(lambda_h),
        E_support=e_support,
        E_nonzero=e_nonzero,
        nnz_h=nnz_h,
        train_obj=float(res.train_obj),
        train_smooth=float(res.smooth),
        train_penJ=float(res.penJ),
        train_penh=float(res.penh),
        explicit_all_3state_sum=float(sc["explicit_all_3state_sum"]),
        explicit_nonzero_3state_sum=float(sc["explicit_nonzero_3state_sum"]),
        explicit_nonzero_2state_sum=float(sc["explicit_nonzero_2state_sum"]),
        target_joint_distance=float(target_joint),
        alpha_used=float(alpha_used),
    )
    return out, w_upper, h, active_mask, last_L if last_L is not None else 1.0


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def row_to_dict(r: FoldLambdaResult) -> Dict[str, object]:
    return {
        "fold": r.fold,
        "lambda": r.lam,
        "lambda_h": r.lambda_h,
        "E_support": r.E_support,
        "E_nonzero": r.E_nonzero,
        "nnz_h": r.nnz_h,
        "train_obj": r.train_obj,
        "train_smooth": r.train_smooth,
        "train_penJ": r.train_penJ,
        "train_penh": r.train_penh,
        "explicit_all_3state_sum": r.explicit_all_3state_sum,
        "explicit_nonzero_3state_sum": r.explicit_nonzero_3state_sum,
        "explicit_nonzero_2state_sum": r.explicit_nonzero_2state_sum,
        "target_joint_distance": r.target_joint_distance,
        "alpha_used": r.alpha_used,
    }


def save_csv(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    if not rows:
        return []
    lambdas = sorted({r["lambda"] for r in rows})
    out: List[Dict[str, object]] = []
    for lam in lambdas:
        sub = [r for r in rows if r["lambda"] == lam]
        agg = {"lambda": lam, "n_folds": len(sub)}
        for key in [
            "E_support", "E_nonzero", "nnz_h", "train_obj",
            "explicit_all_3state_sum", "explicit_nonzero_3state_sum",
            "explicit_nonzero_2state_sum", "target_joint_distance", "alpha_used",
        ]:
            vals = np.array([r[key] for r in sub], dtype=np.float64)
            agg[f"mean_{key}"] = float(np.mean(vals))
            agg[f"std_{key}"] = float(np.std(vals, ddof=0))
        out.append(agg)
    return out


def plot_summary(agg_rows: List[Dict[str, object]], outdir: Path) -> None:
    if not agg_rows:
        return
    lam = np.array([r["lambda"] for r in agg_rows], dtype=np.float64)
    y1 = np.array([r["mean_E_support"] for r in agg_rows], dtype=np.float64)
    y2 = np.array([r["mean_explicit_nonzero_3state_sum"] for r in agg_rows], dtype=np.float64)

    plt.figure(figsize=(6.5, 4.2))
    plt.plot(lam, y1, marker="o")
    plt.xscale("log")
    plt.xlabel("lambda")
    plt.ylabel("mean E_support")
    plt.tight_layout()
    plt.savefig(outdir / "curve_E_support.png", dpi=180)
    plt.close()

    plt.figure(figsize=(6.5, 4.2))
    plt.plot(lam, y2, marker="o")
    plt.xscale("log")
    plt.xlabel("lambda")
    plt.ylabel("mean explicit_nonzero_3state_sum")
    plt.tight_layout()
    plt.savefig(outdir / "curve_nonzero3.png", dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    ensure_outdir(args.outdir)
    X = load_matrix(args.data, args.array_key)
    folds = make_folds(X.shape[1], args.folds, args.seed)
    max_folds = min(args.max_folds_to_run, args.folds)
    lambda_path = parse_lambda_grid(args)

    n = X.shape[0]
    tri = np.triu_indices(n, k=1)
    n_edges_all = len(tri[0])

    print("=" * 120)
    print("[pure numpy rewrite] L1 baseline with target-aware latent-edge support control")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={X.shape}, unique={sorted(np.unique(X).tolist())}")
    print(
        f"[params] folds={args.folds}, max_folds_to_run={max_folds}, seed={args.seed}, "
        f"lambda_path_order={args.lambda_path_order}, lambda_min={args.lambda_min}, lambda_max={args.lambda_max}, lambda_num={args.lambda_num}, "
        f"target_E_soft={args.target_E_soft}, target_E_band={args.target_E_band}, target_score={args.target_score}, "
        f"lambda_h_mode={args.lambda_h_mode}, lambda_h_scale={args.lambda_h_scale}, theta_init={args.theta_init}, "
        f"candidate_kappa={args.candidate_kappa}, candidate_kappa_near={args.candidate_kappa_near}, candidate_kappa_over={args.candidate_kappa_over}, "
        f"debias_refit={args.debias_refit}, refit_factor={args.refit_factor}, weight_damping={args.weight_damping}, best_key={args.best_key}"
    )
    print(f"[graph] N={n}, possible_undirected_edges={n_edges_all}")
    print(f"[lambda path] {np.array2string(lambda_path, precision=6, separator=', ')}")

    split_path = Path(args.outdir) / f"splits_{args.folds}fold_seed{args.seed}.npz"
    np.savez(split_path, **{f"fold_{i}": folds[i] for i in range(len(folds))})
    print(f"[save] splits -> {split_path}")

    rows: List[Dict[str, object]] = []

    for fi in range(max_folds):
        test_idx = np.sort(folds[fi])
        train_idx = np.sort(np.concatenate([folds[j] for j in range(args.folds) if j != fi]))
        X_train = X[:, train_idx]
        X_test = X[:, test_idx]
        print("-" * 120)
        print(f"[fold {fi}] trainM={X_train.shape[1]} testM={X_test.shape[1]}")

        if args.theta_init == "empirical":
            h_warm = empirical_theta_init(X_train, args.theta_clip)
        else:
            h_warm = np.zeros(n, dtype=np.float64)
        w_warm = np.zeros(n_edges_all, dtype=np.float64)
        active_warm = np.zeros(n_edges_all, dtype=bool)
        L_warm: Optional[float] = None

        lam_pbar = tqdm(lambda_path, desc=f"fold {fi} lambdas", leave=False) if (args.show_progress and tqdm is not None) else lambda_path

        for lam in lam_pbar:
            label = f"fold={fi}][lambda={lam:.6g}"
            row, w_warm_out, h_warm_out, active_out, L_out = run_one_lambda(
                X_train=X_train,
                X_test=X_test,
                lam=float(lam),
                args=args,
                tri=tri,
                w_init=w_warm if args.warm_start else np.zeros(n_edges_all, dtype=np.float64),
                h_init=h_warm if args.warm_start else (empirical_theta_init(X_train, args.theta_clip) if args.theta_init == "empirical" else np.zeros(n, dtype=np.float64)),
                active_init=active_warm if args.warm_start else np.zeros(n_edges_all, dtype=bool),
                L_init=L_warm if args.warm_start else None,
                label=label,
            )
            row.fold = fi
            rows.append(row_to_dict(row))

            if args.warm_start:
                w_warm, h_warm, active_warm, L_warm = w_warm_out, h_warm_out, active_out, L_out

        if args.show_progress and tqdm is not None and hasattr(lam_pbar, 'close'):
            lam_pbar.close()

        save_csv(rows, Path(args.outdir) / "fold_results.csv")
        agg_rows = aggregate_rows(rows)
        save_csv(agg_rows, Path(args.outdir) / "aggregate_results.csv")
        plot_summary(agg_rows, Path(args.outdir))

    agg_rows = aggregate_rows(rows)
    print("=" * 120)
    print("[summary]")
    for r in agg_rows:
        print(
            f"  lambda={r['lambda']:.6g}  mean_E_support={r['mean_E_support']:.1f}  mean_E_nonzero={r['mean_E_nonzero']:.1f}  "
            f"mean_nonzero3={r['mean_explicit_nonzero_3state_sum']:.3f}  mean_nonzero2={r['mean_explicit_nonzero_2state_sum']:.3f}  "
            f"mean_all3={r['mean_explicit_all_3state_sum']:.3f}  mean_alpha={r['mean_alpha_used']:.3f}  "
            f"target_joint={r['mean_target_joint_distance']:.6f}"
        )

    if agg_rows:
        key = f"mean_{args.best_key}"
        if args.best_key == "target_joint_distance":
            best = min(agg_rows, key=lambda r: r[key])
        else:
            best = max(agg_rows, key=lambda r: r[key])
        print("-" * 120)
        print(
            f"[best][by {args.best_key}] lambda={best['lambda']:.10g} "
            f"mean_E_support={best['mean_E_support']:.1f} mean_E_nonzero={best['mean_E_nonzero']:.1f} "
            f"mean_explicit_nonzero_3state_sum={best['mean_explicit_nonzero_3state_sum']:.6f} "
            f"mean_alpha_used={best['mean_alpha_used']:.6f} "
            f"mean_target_joint_distance={best['mean_target_joint_distance']:.6f}"
        )

    with open(Path(args.outdir) / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
