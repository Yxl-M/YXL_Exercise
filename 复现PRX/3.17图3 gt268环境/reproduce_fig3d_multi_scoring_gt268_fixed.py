#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Graph-tool 2.68: theta-reflective training + multi-path held-out scoring
for the Brazilian congress votes example in Fig. 3(d).

Purpose
-------
This script keeps the more reliable theta-reflective training schedule, but the
main addition is *parallel scoring conventions* on the SAME trained state.
This is meant to diagnose why the raw held-out score differs so much from the
paper's plotted values.

What it computes on each fold
-----------------------------
Using one trained state, it evaluates several candidate held-out scoring paths:

A. Raw explicit 3-state pseudolog-likelihood over ALL held-out entries
B. Raw explicit 3-state pseudolog-likelihood over NONZERO held-out entries only
C. Means normalized by entries / nonzero entries / test columns / nodes
D. Raw graph-tool test-state score (-test_state.get_S()) when dispatch works
E. Baseline comparisons:
   - 3-state uniform baseline over all entries
   - 3-state uniform baseline over nonzero entries only
   - 2-state uniform baseline over nonzero entries only
   - theta-only (W = 0) baseline
   - independent row-marginal baseline from training data

The goal is not to assume which one is the paper's exact plotting convention,
but to print and save all of them so you can compare the magnitudes directly.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import math
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import graph_tool.all as gt


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    gt.seed_rng(int(seed))


def set_threads(threads: int) -> None:
    try:
        gt.openmp_set_num_threads(int(threads))
    except Exception:
        pass


def load_votes_matrix(npz_path: str, key: Optional[str] = None) -> np.ndarray:
    data = np.load(npz_path, allow_pickle=True)
    if key is not None:
        X = np.asarray(data[key])
    else:
        X = None
        for k in ["X", "data", "votes", "s"]:
            if k in data and np.asarray(data[k]).ndim == 2:
                X = np.asarray(data[k])
                break
        if X is None:
            for k in data.files:
                arr = np.asarray(data[k])
                if arr.ndim == 2:
                    X = arr
                    break
        if X is None:
            raise ValueError(f"No 2D matrix found in {npz_path}. Keys: {data.files}")

    if not np.issubdtype(X.dtype, np.integer):
        if np.allclose(X, np.rint(X)):
            X = np.rint(X).astype(np.int32)
        else:
            raise ValueError("Votes matrix is not integer-like.")
    else:
        X = X.astype(np.int32, copy=False)

    uniq = np.unique(X)
    if not set(map(int, uniq)).issubset({-1, 0, 1}):
        raise ValueError(f"Unexpected values {uniq.tolist()}, expected subset of [-1,0,1].")
    return X


def make_folds(num_cols: int, folds: int, seed: int) -> List[np.ndarray]:
    idx = np.arange(num_cols, dtype=np.int64)
    rng = np.random.RandomState(seed)
    rng.shuffle(idx)
    return [np.asarray(x, dtype=np.int64) for x in np.array_split(idx, folds)]


def preview_values(x: np.ndarray, head: int = 8, tail: int = 8) -> str:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size <= head + tail + 2:
        return np.array2string(arr, precision=5, separator=", ")
    left = np.array2string(arr[:head], precision=5, separator=", ")
    right = np.array2string(arr[-tail:], precision=5, separator=", ")
    return f"{left[:-1]}, ..., {right[1:]}"


# -----------------------------------------------------------------------------
# Theta initialization
# -----------------------------------------------------------------------------

def empirical_theta_bias_three_state(X: np.ndarray, clip: float = 4.0, eps: float = 0.5) -> np.ndarray:
    n_plus = np.sum(X == 1, axis=1).astype(np.float64)
    n_minus = np.sum(X == -1, axis=1).astype(np.float64)
    theta = 0.5 * np.log((n_plus + eps) / (n_minus + eps))
    theta = np.clip(theta, -clip, clip)
    return theta.astype(np.float64, copy=False)


def quantize_values(x: np.ndarray, bins: int) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if bins <= 1:
        c = float(np.mean(x))
        return np.full_like(x, c), np.array([c], dtype=np.float64)

    qs = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(x, qs)
    edges = np.unique(edges)
    if edges.size <= 2:
        uniq = np.unique(x)
        if uniq.size == 1:
            return np.full_like(x, uniq[0]), uniq.astype(np.float64)
        return x.astype(np.float64), uniq.astype(np.float64)

    mids = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.searchsorted(edges[1:-1], x, side="right"), 0, len(mids) - 1)
    qx = mids[idx]
    return qx.astype(np.float64, copy=False), np.unique(qx)


# -----------------------------------------------------------------------------
# Entropy presets
# -----------------------------------------------------------------------------

def data_only_entropy_args() -> Dict[str, object]:
    return dict(
        sbm=False,
        xdist=False,
        tdist=False,
        density=False,
        xl1=0,
        tl1=0,
        alpha=1,
        delta=0.0,
    )


def mdl_entropy_args(use_sbm: bool) -> Dict[str, object]:
    return dict(sbm=use_sbm)


# -----------------------------------------------------------------------------
# Diagnostics
# -----------------------------------------------------------------------------

def _safe_unique_count(x: np.ndarray, tol: float = 1e-12) -> int:
    if x.size == 0:
        return 0
    xs = np.sort(np.asarray(x, dtype=np.float64))
    count = 1
    last = xs[0]
    for v in xs[1:]:
        if abs(v - last) > tol:
            count += 1
            last = v
    return count


def state_theta_array(state) -> np.ndarray:
    return np.asarray(state.get_theta().a, dtype=np.float64).copy()


def state_xvals_array(state) -> np.ndarray:
    return np.asarray(state.get_xvals(), dtype=np.float64)


def state_tvals_array(state) -> np.ndarray:
    return np.asarray(state.get_tvals(), dtype=np.float64)


def extract_state_summary(state, use_sbm: bool) -> Dict[str, object]:
    theta = state_theta_array(state)
    xvals = state_xvals_array(state)
    tvals = state_tvals_array(state)
    return {
        "edges": int(state.get_graph().num_edges()),
        "train_entropy": float(state.entropy(sbm=use_sbm)),
        "train_data_negloglik": float(state.get_S()),
        "x_categories": int(len(xvals)),
        "t_categories": int(len(tvals)),
        "theta_unique_count": int(_safe_unique_count(theta)),
        "xvals": [float(x) for x in xvals.tolist()],
        "tvals": [float(x) for x in tvals.tolist()],
        "theta_min": float(theta.min()) if theta.size else 0.0,
        "theta_max": float(theta.max()) if theta.size else 0.0,
        "theta_mean": float(theta.mean()) if theta.size else 0.0,
        "theta_std": float(theta.std()) if theta.size else 0.0,
        "theta_q05": float(np.quantile(theta, 0.05)) if theta.size else 0.0,
        "theta_q50": float(np.quantile(theta, 0.50)) if theta.size else 0.0,
        "theta_q95": float(np.quantile(theta, 0.95)) if theta.size else 0.0,
    }


def print_theta_line(prefix: str, summary: Dict[str, object]) -> None:
    tvals = np.asarray(summary["tvals"], dtype=np.float64)
    print(
        f"{prefix} theta[min,max,std,q05,q50,q95]=(" \
        f"{summary['theta_min']:.4g},{summary['theta_max']:.4g},{summary['theta_std']:.4g}," \
        f"{summary['theta_q05']:.4g},{summary['theta_q50']:.4g},{summary['theta_q95']:.4g})  "
        f"Kt={summary['t_categories']}  theta_unique={summary['theta_unique_count']}  "
        f"tvals_preview={preview_values(tvals)}"
    )


# -----------------------------------------------------------------------------
# Scoring helpers
# -----------------------------------------------------------------------------

def _log1p_2cosh_stable(z: np.ndarray) -> np.ndarray:
    a = np.abs(z)
    return a + np.log1p(np.exp(-a) + np.exp(-2.0 * a))


def _build_dense_W_and_theta(trained_state) -> Tuple[np.ndarray, np.ndarray]:
    g = trained_state.get_graph()
    xprop = trained_state.get_x()
    theta = state_theta_array(trained_state)
    N = theta.shape[0]
    W = np.zeros((N, N), dtype=np.float64)
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = float(xprop[e])
        W[u, v] = w
        if not g.is_directed() and u != v:
            W[v, u] = w
    return W, theta


def _ll_matrix_given_H(S: np.ndarray, H: np.ndarray) -> np.ndarray:
    return S * H - _log1p_2cosh_stable(H)


def _masked_stats(name: str, ll_matrix: np.ndarray, mask: np.ndarray, n_cols: int, n_nodes: int) -> Dict[str, float]:
    count = int(mask.sum())
    if count == 0:
        return {
            f"{name}_count": 0,
            f"{name}_sum": float("nan"),
            f"{name}_mean_per_selected": float("nan"),
            f"{name}_mean_per_column": float("nan"),
            f"{name}_mean_per_node": float("nan"),
        }
    s = float(ll_matrix[mask].sum())
    return {
        f"{name}_count": count,
        f"{name}_sum": s,
        f"{name}_mean_per_selected": s / count,
        f"{name}_mean_per_column": s / n_cols,
        f"{name}_mean_per_node": s / n_nodes,
    }


def _independent_row_marginal_loglik(X_train: np.ndarray, X_test: np.ndarray, eps: float = 1e-6) -> float:
    N, Mtr = X_train.shape
    counts_m1 = np.sum(X_train == -1, axis=1).astype(np.float64) + eps
    counts_0 = np.sum(X_train == 0, axis=1).astype(np.float64) + eps
    counts_p1 = np.sum(X_train == 1, axis=1).astype(np.float64) + eps
    denom = counts_m1 + counts_0 + counts_p1
    p_m1 = counts_m1 / denom
    p_0 = counts_0 / denom
    p_p1 = counts_p1 / denom

    ll = 0.0
    for i in range(N):
        row = X_test[i]
        ll += np.sum(np.where(row == -1, np.log(p_m1[i]), np.where(row == 0, np.log(p_0[i]), np.log(p_p1[i]))))
    return float(ll)


def _theta_only_loglik(S: np.ndarray, theta: np.ndarray) -> np.ndarray:
    H0 = theta[:, None]
    return _ll_matrix_given_H(S, H0)


def _uniform_loglik_all(count: int) -> float:
    return -float(count) * math.log(3.0)


def _uniform_loglik_nonzero_3state(count: int) -> float:
    return -float(count) * math.log(3.0)


def _uniform_loglik_nonzero_2state(count: int) -> float:
    return -float(count) * math.log(2.0)


def multi_score_heldout(X_train: np.ndarray, X_test: np.ndarray, trained_state, use_sbm: bool) -> Dict[str, object]:
    route = None
    exact_ll = None
    exact_err = None

    try:
        test_state = gt.PseudoIsingBlockState(
            X_test,
            g=trained_state.get_graph(),
            x=trained_state.get_x(),
            theta=trained_state.get_theta(),
            has_zero=True,
            nested=use_sbm,
            entropy_args=data_only_entropy_args(),
        )
        exact_ll = -float(test_state.get_S())
        route = "graph-tool-test-state-get_S"
    except Exception as e:
        exact_err = repr(e)

    W, theta = _build_dense_W_and_theta(trained_state)
    S = np.asarray(X_test, dtype=np.float64)
    H = theta[:, None] + W @ S
    ll_matrix = _ll_matrix_given_H(S, H)

    mask_all = np.ones_like(S, dtype=bool)
    mask_nonzero = (S != 0)
    mask_pos = (S == 1)
    mask_neg = (S == -1)

    out: Dict[str, object] = {
        "scoring_route_exact": route,
        "graph_tool_exact_sum_all": None if exact_ll is None else float(exact_ll),
        "graph_tool_exact_error": exact_err,
        "test_num_nodes": int(S.shape[0]),
        "test_num_columns": int(S.shape[1]),
    }

    out.update(_masked_stats("explicit_all", ll_matrix, mask_all, S.shape[1], S.shape[0]))
    out.update(_masked_stats("explicit_nonzero", ll_matrix, mask_nonzero, S.shape[1], S.shape[0]))
    out.update(_masked_stats("explicit_pos", ll_matrix, mask_pos, S.shape[1], S.shape[0]))
    out.update(_masked_stats("explicit_neg", ll_matrix, mask_neg, S.shape[1], S.shape[0]))

    col_sums_all = ll_matrix.sum(axis=0)
    col_sums_nonzero = np.array([ll_matrix[:, j][mask_nonzero[:, j]].sum() for j in range(S.shape[1])], dtype=np.float64)
    out.update({
        "explicit_all_column_sums": col_sums_all.tolist(),
        "explicit_nonzero_column_sums": col_sums_nonzero.tolist(),
        "explicit_all_mean_over_columns": float(col_sums_all.mean()),
        "explicit_all_std_over_columns": float(col_sums_all.std()),
        "explicit_nonzero_mean_over_columns": float(col_sums_nonzero.mean()),
        "explicit_nonzero_std_over_columns": float(col_sums_nonzero.std()),
    })

    # Baselines
    count_all = int(mask_all.sum())
    count_nz = int(mask_nonzero.sum())
    uniform_all = _uniform_loglik_all(count_all)
    uniform_nz_3 = _uniform_loglik_nonzero_3state(count_nz)
    uniform_nz_2 = _uniform_loglik_nonzero_2state(count_nz)
    indep_row = _independent_row_marginal_loglik(X_train, X_test)
    theta_only_mat = _theta_only_loglik(S, theta)
    theta_only_all = float(theta_only_mat.sum())
    theta_only_nz = float(theta_only_mat[mask_nonzero].sum()) if count_nz > 0 else float("nan")

    out.update({
        "baseline_uniform_all_sum": uniform_all,
        "baseline_uniform_nonzero_3state_sum": uniform_nz_3,
        "baseline_uniform_nonzero_2state_sum": uniform_nz_2,
        "baseline_independent_row_sum": indep_row,
        "baseline_theta_only_all_sum": theta_only_all,
        "baseline_theta_only_nonzero_sum": theta_only_nz,
        "delta_all_minus_uniform_all": float(out["explicit_all_sum"] - uniform_all),
        "delta_all_minus_independent_row": float(out["explicit_all_sum"] - indep_row),
        "delta_all_minus_theta_only": float(out["explicit_all_sum"] - theta_only_all),
        "delta_nonzero_minus_uniform_nonzero_3state": float(out["explicit_nonzero_sum"] - uniform_nz_3) if count_nz > 0 else float("nan"),
        "delta_nonzero_minus_uniform_nonzero_2state": float(out["explicit_nonzero_sum"] - uniform_nz_2) if count_nz > 0 else float("nan"),
        "delta_nonzero_minus_theta_only_nonzero": float(out["explicit_nonzero_sum"] - theta_only_nz) if count_nz > 0 else float("nan"),
    })

    if exact_ll is not None:
        out["exact_minus_explicit_all"] = float(exact_ll - out["explicit_all_sum"])
        out["exact_minus_uniform_all"] = float(exact_ll - uniform_all)
    else:
        out["exact_minus_explicit_all"] = None
        out["exact_minus_uniform_all"] = None

    return out


def print_score_table(scores: Dict[str, object], prefix: str = "") -> None:
    keys = [
        "graph_tool_exact_sum_all",
        "explicit_all_sum",
        "explicit_nonzero_sum",
        "explicit_all_mean_per_selected",
        "explicit_nonzero_mean_per_selected",
        "explicit_all_mean_over_columns",
        "explicit_nonzero_mean_over_columns",
        "baseline_uniform_all_sum",
        "baseline_independent_row_sum",
        "baseline_theta_only_all_sum",
        "delta_all_minus_uniform_all",
        "delta_all_minus_independent_row",
        "delta_all_minus_theta_only",
        "baseline_uniform_nonzero_3state_sum",
        "baseline_uniform_nonzero_2state_sum",
        "baseline_theta_only_nonzero_sum",
        "delta_nonzero_minus_uniform_nonzero_3state",
        "delta_nonzero_minus_uniform_nonzero_2state",
        "delta_nonzero_minus_theta_only_nonzero",
    ]
    print(prefix + f"counts: all={scores['explicit_all_count']}, nonzero={scores['explicit_nonzero_count']}, pos={scores['explicit_pos_count']}, neg={scores['explicit_neg_count']}")
    for k in keys:
        v = scores.get(k, None)
        if isinstance(v, float):
            print(prefix + f"{k:40s} = {v: .6f}")
        else:
            print(prefix + f"{k:40s} = {v}")
    if scores.get("graph_tool_exact_error") is not None:
        print(prefix + f"graph_tool_exact_error = {scores['graph_tool_exact_error']}")


# -----------------------------------------------------------------------------
# State building
# -----------------------------------------------------------------------------

def build_state(X_train: np.ndarray, use_sbm: bool, theta_bins: int, theta_clip: float):
    g = gt.Graph(X_train.shape[0], directed=False)

    theta0_raw = empirical_theta_bias_three_state(X_train, clip=theta_clip)
    theta0_quant, theta0_vals = quantize_values(theta0_raw, bins=theta_bins)

    theta_prop = g.new_vp("double")
    theta_prop.a = np.asarray(theta0_quant, dtype=np.float64)

    state = gt.PseudoIsingBlockState(
        X_train,
        g=g,
        theta=theta_prop,
        x=1.0,
        has_zero=True,
        nested=use_sbm,
        entropy_args=dict(delta=1e-8),
    )
    state.get_theta().a = np.asarray(theta0_quant, dtype=np.float64)

    init_requested = {
        "theta0_requested_min": float(theta0_quant.min()),
        "theta0_requested_max": float(theta0_quant.max()),
        "theta0_requested_mean": float(theta0_quant.mean()),
        "theta0_requested_std": float(theta0_quant.std()),
        "theta0_requested_categories": int(len(theta0_vals)),
        "theta0_requested_values": [float(x) for x in theta0_vals.tolist()],
    }
    init_actual = extract_state_summary(state, use_sbm)
    return state, init_requested, init_actual


# -----------------------------------------------------------------------------
# Optimization schedule
# -----------------------------------------------------------------------------

def theta_data_warmup(state, rounds: int, niter: int, label: str,
                      history: List[Dict[str, object]], verbose: bool) -> None:
    for r in range(rounds):
        ret = state.theta_mcmc_sweep(
            beta=np.inf,
            niter=niter,
            parallel=False,
            entropy_args=data_only_entropy_args(),
        )
        dS = float(ret[0])
        nmoves = int(ret[1]) if len(ret) > 1 else -1
        info = extract_state_summary(state, use_sbm=False)
        info.update({"stage": "theta_data_warmup", "round": r + 1, "dS": dS, "nmoves": nmoves})
        history.append(info)
        if verbose:
            print(f"    [{label}] theta-data {r+1:02d}: dS={dS: .6g}  moves={nmoves}")
            print_theta_line("      ", info)
        if abs(dS) < 1e-12:
            break



def edge_mcmc_sweep_compat(state, *, beta, niter, kappa, entropy_args):
    """Compatibility wrapper for graph-tool 2.68 edge_mcmc_sweep().

    In 2.68 the candidate-edge parameter is `k`, not `kappa`, and the method
    does not accept the generic partition-MCMC keywords `c` and `d`.
    """
    return state.edge_mcmc_sweep(
        beta=beta,
        niter=niter,
        k=kappa,
        entropy_args=entropy_args,
    )


def edge_multiflip_mcmc_sweep_compat(state, *, beta, niter, entropy_args):
    """Compatibility wrapper for graph-tool 2.68 edge_multiflip_mcmc_sweep().

    The 2.68 API exposes `edge_multiflip_mcmc_sweep` rather than a generic
    `multiflip_mcmc_sweep`, and it does not accept `kappa`, `d`, `psingle`, or
    `pbind`. We keep only the arguments supported by 2.68.
    """
    return state.edge_multiflip_mcmc_sweep(
        beta=beta,
        niter=niter,
        pmerge=1,
        psplit=1,
        pmergesplit=1,
        pmovelabel=1,
        gibbs_sweeps=5,
        c=1,
        entropy_args=entropy_args,
    )


def tvals_sweep_compat(state, *, beta, niter, entropy_args):
    """Compatibility wrapper for graph-tool 2.68 tvals_sweep()."""
    return state.tvals_sweep(
        beta=beta,
        niter=niter,
        entropy_args=entropy_args,
    )

def edge_warmup(state, use_sbm: bool, rounds: int, niter: int, kappa: int,
                label: str, history: List[Dict[str, object]], verbose: bool) -> None:
    for r in range(rounds):
        ret = edge_mcmc_sweep_compat(
            state,
            beta=np.inf,
            niter=niter,
            kappa=kappa,
            entropy_args=mdl_entropy_args(use_sbm),
        )
        dS = float(ret[0])
        info = extract_state_summary(state, use_sbm=use_sbm)
        info.update({"stage": "edge_warmup", "round": r + 1, "dS": dS})
        history.append(info)
        if verbose:
            print(
                f"    [{label}] edge-warmup {r+1:02d}: dS={dS: .6g}  "
                f"S={info['train_entropy']: .6g}  E={info['edges']}  Kx={info['x_categories']}  Kt={info['t_categories']}"
            )
            print_theta_line("      ", info)


def fit_state(state, use_sbm: bool, args, label: str, verbose: bool = True):
    history: List[Dict[str, object]] = []

    theta_data_warmup(
        state,
        rounds=args.theta_data_rounds,
        niter=args.theta_data_niter,
        label=label,
        history=history,
        verbose=verbose,
    )

    edge_warmup(
        state,
        use_sbm=use_sbm,
        rounds=args.edge_warmup_rounds,
        niter=args.edge_warmup_niter,
        kappa=args.kappa,
        label=label,
        history=history,
        verbose=verbose,
    )

    bestS = float(state.entropy(sbm=use_sbm))
    stall = 0

    for r in range(args.full_rounds):
        dS_total = 0.0
        moves_total = 0

        ret = edge_mcmc_sweep_compat(
            state,
            beta=np.inf,
            niter=args.sweep_niter,
            kappa=args.kappa,
            entropy_args=mdl_entropy_args(use_sbm),
        )
        dS_total += float(ret[0])

        ret = state.theta_mcmc_sweep(
            beta=np.inf,
            niter=args.theta_protect_niter,
            parallel=False,
            entropy_args=mdl_entropy_args(use_sbm),
        )
        dS_total += float(ret[0])
        moves_total += int(ret[1]) if len(ret) > 1 else 0

        ret = edge_multiflip_mcmc_sweep_compat(
            state,
            beta=np.inf,
            niter=max(1, args.sweep_niter // 2),
            entropy_args=mdl_entropy_args(use_sbm),
        )
        dS_total += float(ret[0])
        moves_total += int(ret[1]) if len(ret) > 1 else 0

        if args.tvals_period > 0 and ((r + 1) % args.tvals_period == 0):
            try:
                ret = tvals_sweep_compat(
                    state,
                    beta=np.inf,
                    niter=args.tvals_niter,
                    entropy_args=mdl_entropy_args(use_sbm),
                )
                dS_total += float(ret[0])
                moves_total += int(ret[1]) if len(ret) > 1 else 0
            except Exception:
                pass

        info = extract_state_summary(state, use_sbm=use_sbm)
        info.update({
            "stage": "full",
            "round": r + 1,
            "dS": float(dS_total),
            "nmoves": int(moves_total),
        })
        history.append(info)

        if verbose:
            print(
                f"    [{label}] full {r+1:02d}: dS={dS_total: .6g}  "
                f"S={info['train_entropy']: .6g}  dataS={info['train_data_negloglik']: .6g}  "
                f"E={info['edges']}  Kx={info['x_categories']}  Kt={info['t_categories']}  moves={moves_total}"
            )
            print_theta_line("      ", info)

        curS = float(info["train_entropy"])
        if curS < bestS - args.conv_tol:
            bestS = curS
            stall = 0
        else:
            stall += 1
        if stall >= args.stall_rounds:
            if verbose:
                print(f"    [{label}] stop: no sizable improvement for {stall} rounds.")
            break

    for r in range(args.refine_rounds):
        dS_total = 0.0
        ret = edge_mcmc_sweep_compat(
            state,
            beta=np.inf,
            niter=max(2, args.sweep_niter),
            kappa=args.kappa,
            entropy_args=mdl_entropy_args(use_sbm),
        )
        dS_total += float(ret[0])

        ret = state.theta_mcmc_sweep(
            beta=np.inf,
            niter=max(5, args.theta_protect_niter // 2),
            parallel=False,
            entropy_args=mdl_entropy_args(use_sbm),
        )
        dS_total += float(ret[0])

        info = extract_state_summary(state, use_sbm=use_sbm)
        info.update({"stage": "refine", "round": r + 1, "dS": dS_total})
        history.append(info)

        if verbose:
            print(
                f"    [{label}] refine {r+1:02d}: dS={dS_total: .6g}  "
                f"S={info['train_entropy']: .6g}  E={info['edges']}  Kx={info['x_categories']}  Kt={info['t_categories']}"
            )
            print_theta_line("      ", info)

    return state, history


# -----------------------------------------------------------------------------
# Fold-level run
# -----------------------------------------------------------------------------

def run_method_on_fold(X_train: np.ndarray, X_test: np.ndarray, use_sbm: bool, seed: int, args,
                       method_name: str, fold_idx: int, verbose: bool = True) -> Dict[str, object]:
    set_seed(seed)
    state, init_requested, init_actual = build_state(
        X_train,
        use_sbm=use_sbm,
        theta_bins=args.theta_bins,
        theta_clip=args.theta_clip,
    )

    label = f"{method_name}/fold{fold_idx}"
    if verbose:
        print(
            f"  [{label}] requested theta-init: min={init_requested['theta0_requested_min']:.4g}, "
            f"max={init_requested['theta0_requested_max']:.4g}, mean={init_requested['theta0_requested_mean']:.4g}, "
            f"std={init_requested['theta0_requested_std']:.4g}, K0={init_requested['theta0_requested_categories']}, "
            f"values={init_requested['theta0_requested_values']}"
        )
        print_theta_line(f"  [{label}] actual state theta right after build:", init_actual)

    post_build = extract_state_summary(state, use_sbm)
    if verbose:
        print_theta_line(f"  [{label}] after-build:", post_build)

    state, history = fit_state(state, use_sbm=use_sbm, args=args, label=label, verbose=verbose)
    final_summary = extract_state_summary(state, use_sbm=use_sbm)
    scores = multi_score_heldout(X_train, X_test, state, use_sbm=use_sbm)

    if verbose:
        print_score_table(scores, prefix=f"  [{label}] score/ ")
        print(
            f"[{method_name}] fold {fold_idx + 1} done: "
            f"raw-all={scores['explicit_all_sum']:.6f}, raw-nonzero={scores['explicit_nonzero_sum']:.6f}, "
            f"per-entry={scores['explicit_all_mean_per_selected']:.6f}, route={scores['scoring_route_exact']}, "
            f"E={final_summary['edges']}, Kx={final_summary['x_categories']}, Kt={final_summary['t_categories']}, "
            f"theta_std={final_summary['theta_std']:.6f}, theta_unique={final_summary['theta_unique_count']}"
        )
        if scores["graph_tool_exact_error"] is not None:
            print(f"[{method_name}] exact scorer error: {scores['graph_tool_exact_error']}")

    return {
        "init_requested": init_requested,
        "init_actual": init_actual,
        "post_build": post_build,
        "history": history,
        "final": final_summary,
        "scores": scores,
        "theta": state_theta_array(state).tolist(),
    }


# -----------------------------------------------------------------------------
# CV
# -----------------------------------------------------------------------------

def run_cv(X: np.ndarray, method: str, args) -> Dict[str, object]:
    use_sbm = (method == "MDL+SBM")
    folds = make_folds(X.shape[1], args.folds, args.seed)
    max_folds = args.max_folds if args.max_folds is not None else args.folds
    fold_results = []

    for fold_idx, test_idx in enumerate(folds[:max_folds]):
        train_idx = np.setdiff1d(np.arange(X.shape[1]), test_idx, assume_unique=False)
        X_train = X[:, train_idx]
        X_test = X[:, test_idx]
        seed = args.seed + 1009 * fold_idx

        print("-" * 120)
        print(f"[{method}] fold {fold_idx + 1}/{max_folds}: trainM={X_train.shape[1]}  testM={X_test.shape[1]}  seed={seed}")
        res = run_method_on_fold(X_train, X_test, use_sbm=use_sbm, seed=seed,
                                 args=args, method_name=method, fold_idx=fold_idx, verbose=True)
        fold_results.append(res)

    # Aggregate a few key score paths across folds
    agg_keys = [
        "explicit_all_sum",
        "explicit_nonzero_sum",
        "explicit_all_mean_per_selected",
        "explicit_nonzero_mean_per_selected",
        "explicit_all_mean_over_columns",
        "explicit_nonzero_mean_over_columns",
        "delta_all_minus_uniform_all",
        "delta_all_minus_independent_row",
        "delta_all_minus_theta_only",
        "delta_nonzero_minus_uniform_nonzero_3state",
        "delta_nonzero_minus_uniform_nonzero_2state",
        "delta_nonzero_minus_theta_only_nonzero",
    ]
    summary = {
        "fold_results": fold_results,
        "aggregate": {},
    }
    for k in agg_keys:
        vals = [fr["scores"][k] for fr in fold_results if isinstance(fr["scores"].get(k), float) and np.isfinite(fr["scores"][k])]
        if vals:
            summary["aggregate"][k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "values": [float(v) for v in vals],
            }
    return summary


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train theta-reflective MDL/MDL+SBM states and print multiple held-out scoring conventions."
    )
    p.add_argument(
        "--data",
        default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz",
        help="Path to the votes npz file. Default is your usual local path.",
    )
    p.add_argument("--key", default=None, help="Optional npz key for the data matrix")
    p.add_argument("--mode", default="mdl_sbm", choices=["mdl", "mdl_sbm", "both"])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)

    p.add_argument("--theta-bins", type=int, default=9)
    p.add_argument("--theta-clip", type=float, default=4.0)
    p.add_argument("--theta-data-rounds", type=int, default=6)
    p.add_argument("--theta-data-niter", type=int, default=30)
    p.add_argument("--edge-warmup-rounds", type=int, default=4)
    p.add_argument("--edge-warmup-niter", type=int, default=15)
    p.add_argument("--full-rounds", type=int, default=40)
    p.add_argument("--sweep-niter", type=int, default=4)
    p.add_argument("--theta-protect-niter", type=int, default=20)
    p.add_argument("--tvals-period", type=int, default=4)
    p.add_argument("--tvals-niter", type=int, default=20)
    p.add_argument("--refine-rounds", type=int, default=1)
    p.add_argument("--conv-tol", type=float, default=20.0)
    p.add_argument("--stall-rounds", type=int, default=3)
    p.add_argument("--kappa", type=int, default=1)
    p.add_argument("--outdir", default="out_fig3d_multi_scoring_gt268")
    return p


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = build_argparser().parse_args()
    set_threads(args.threads)

    X = load_votes_matrix(args.data, key=args.key)
    uniq = np.unique(X)

    print("=" * 120)
    print("[graph-tool 2.68] theta-reflective multi-scoring Fig. 3(d) helper")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={X.shape}, unique={uniq.tolist()}")
    print(
        f"[params] mode={args.mode}, folds={args.folds}, max_folds={args.max_folds}, seed={args.seed}, "
        f"threads={args.threads}, theta_bins={args.theta_bins}, theta_clip={args.theta_clip}, "
        f"theta_data_rounds={args.theta_data_rounds}, theta_data_niter={args.theta_data_niter}, "
        f"edge_warmup_rounds={args.edge_warmup_rounds}, edge_warmup_niter={args.edge_warmup_niter}, "
        f"full_rounds={args.full_rounds}, sweep_niter={args.sweep_niter}, theta_protect_niter={args.theta_protect_niter}, "
        f"tvals_period={args.tvals_period}, tvals_niter={args.tvals_niter}, refine_rounds={args.refine_rounds}, "
        f"conv_tol={args.conv_tol}, stall_rounds={args.stall_rounds}, kappa={args.kappa}"
    )
    print("=" * 120)

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, object] = {
        "data_path": args.data,
        "shape": [int(X.shape[0]), int(X.shape[1])],
        "unique_values": [int(u) for u in uniq.tolist()],
        "params": vars(args),
        "results": {},
    }

    if args.mode in ("mdl", "both"):
        print("[run] MDL")
        summary["results"]["MDL"] = run_cv(X, method="MDL", args=args)

    if args.mode in ("mdl_sbm", "both"):
        print("[run] MDL+SBM")
        summary["results"]["MDL+SBM"] = run_cv(X, method="MDL+SBM", args=args)

    json_path = outdir / "summary_fig3d_multi_scoring_gt268.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    npz_dict = {}
    for method, res in summary["results"].items():
        for key, agg in res["aggregate"].items():
            arr_key = f"{method.replace('+', 'plus').replace(' ', '_').lower()}_{key}"
            npz_dict[arr_key] = np.asarray(agg["values"], dtype=np.float64)
    npz_path = outdir / "summary_fig3d_multi_scoring_gt268.npz"
    np.savez(npz_path, **npz_dict)

    print("=" * 120)
    print("[done]")
    print(f"[save] json -> {json_path}")
    print(f"[save] npz  -> {npz_path}")
    for method, res in summary["results"].items():
        print(f"[{method}] aggregate score paths:")
        for k, agg in res["aggregate"].items():
            print(f"  {k:40s} = {agg['mean']:.6f} ± {agg['std']:.6f}")


if __name__ == "__main__":
    main()
