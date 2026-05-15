#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Graph-tool 2.68 helper focused on making theta *actually observable* and much
less prone to immediate collapse into a single category.

What this script changes relative to earlier versions
-----------------------------------------------------
1) It validates the REAL theta inside the state immediately after construction,
   instead of trusting only the numpy-side initialization.
2) It explicitly writes the desired theta initialization back into
   state.get_theta().a, so what is printed is the actual state theta.
3) Early theta updates use the pure pseudolikelihood data term
   (-state.get_S()) rather than the full MDL target, to avoid instant collapse
   caused by theta category coding costs.
4) tvals_sweep is disabled during early theta warmup and made much rarer later.
5) Full theta arrays are saved per fold, so you can inspect whether theta is
   really spread out or not.

This is not a claim that it exactly reproduces Fig. 3(d). Its purpose is more
basic and narrower: produce code whose theta diagnostics are faithful to the
actual state, and whose schedule gives theta a fair chance to move.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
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


# -----------------------------------------------------------------------------
# Theta initialization
# -----------------------------------------------------------------------------

def empirical_theta_bias_three_state(X: np.ndarray, clip: float = 4.0, eps: float = 0.5) -> np.ndarray:
    """Three-state bias-only theta initialization.

    For x in {-1,0,1}, with no couplings, a crude but useful plug-in field is
    obtained from the +1 / -1 imbalance:
        theta_i ≈ 0.5 * log((n_plus + eps)/(n_minus + eps))

    This is not a full MLE for the 3-state model, but it gives a directional
    initialization and is often enough to avoid starting from a flat theta=0.
    """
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
# Entropy argument presets
# -----------------------------------------------------------------------------

def data_only_entropy_args() -> Dict[str, object]:
    """Closest Python-level analogue of the source path behind -state.get_S()."""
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
# Theta/state diagnostics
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
    print(
        f"{prefix} theta[min,max,std,q05,q50,q95]=(" \
        f"{summary['theta_min']:.4g},{summary['theta_max']:.4g},{summary['theta_std']:.4g}," \
        f"{summary['theta_q05']:.4g},{summary['theta_q50']:.4g},{summary['theta_q95']:.4g})  "
        f"Kt={summary['t_categories']}  theta_unique={summary['theta_unique_count']}  tvals={summary['tvals']}"
    )


# -----------------------------------------------------------------------------
# Source-like held-out scoring
# -----------------------------------------------------------------------------

def _log1p_2cosh_stable(z: np.ndarray) -> np.ndarray:
    a = np.abs(z)
    return a + np.log1p(np.exp(-a) + np.exp(-2.0 * a))


def explicit_pseudologlik(X_test: np.ndarray, trained_state) -> float:
    g = trained_state.get_graph()
    xprop = trained_state.get_x()
    theta = state_theta_array(trained_state)

    N, _ = X_test.shape
    if theta.shape[0] != N:
        raise RuntimeError(f"theta length mismatch: got {theta.shape[0]}, expected {N}")

    W = np.zeros((N, N), dtype=np.float64)
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = float(xprop[e])
        W[u, v] = w
        if not g.is_directed() and u != v:
            W[v, u] = w

    S = np.asarray(X_test, dtype=np.float64)
    H = theta[:, None] + W @ S
    ll = np.sum(S * H - _log1p_2cosh_stable(H), dtype=np.float64)
    return float(ll)


def source_like_heldout_loglik(X_test: np.ndarray, trained_state, use_sbm: bool) -> Dict[str, object]:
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

    explicit_ll = explicit_pseudologlik(X_test, trained_state)

    if exact_ll is None:
        chosen_ll = explicit_ll
        route = "explicit-fallback-after-dispatch-error"
    else:
        chosen_ll = exact_ll

    return {
        "heldout_loglik": float(chosen_ll),
        "scoring_route": route,
        "graph_tool_exact_loglik": None if exact_ll is None else float(exact_ll),
        "explicit_loglik": float(explicit_ll),
        "exact_minus_explicit": None if exact_ll is None else float(exact_ll - explicit_ll),
        "graph_tool_exact_error": exact_err,
    }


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

    # Critical: validate/overwrite the ACTUAL theta inside the state.
    # The goal here is not to trust the constructor blindly.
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
# Optimization schedule focused on preserving/observing theta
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


def edge_warmup(state, use_sbm: bool, rounds: int, niter: int, kappa: int,
                label: str, history: List[Dict[str, object]], verbose: bool) -> None:
    for r in range(rounds):
        ret = state.edge_mcmc_sweep(
            beta=np.inf,
            niter=niter,
            k=kappa,
            parallel=False,
            entropy_args=mdl_entropy_args(use_sbm),
        )
        dS = float(ret[0])
        nmoves = int(ret[1]) if len(ret) > 1 else -1
        info = extract_state_summary(state, use_sbm)
        info.update({"stage": "edge_warmup", "round": r + 1, "dS": dS, "nmoves": nmoves})
        history.append(info)
        if verbose:
            print(
                f"    [{label}] edge-warmup {r+1:02d}: dS={dS: .6g}  "
                f"S={info['train_entropy']: .6g}  E={info['edges']}  Kx={info['x_categories']}  Kt={info['t_categories']}"
            )
            print_theta_line("      ", info)


def fit_state(state, use_sbm: bool, args, label: str, verbose: bool = True):
    history: List[Dict[str, object]] = []

    # Stage 0: immediately record actual state theta after construction.
    info0 = extract_state_summary(state, use_sbm)
    info0.update({"stage": "after_build", "round": 0, "dS": 0.0, "nmoves": 0})
    history.append(info0)
    if verbose:
        print_theta_line(f"  [{label}] after-build:", info0)

    # Stage 1: fit theta using data term only.
    theta_data_warmup(state, rounds=args.theta_data_rounds, niter=args.theta_data_niter,
                      label=label, history=history, verbose=verbose)

    # Stage 2: grow edges a bit.
    edge_warmup(state, use_sbm=use_sbm, rounds=args.edge_warmup_rounds,
                niter=args.edge_warmup_niter, kappa=args.kappa,
                label=label, history=history, verbose=verbose)

    # Stage 3: full optimization, but keep theta protected via extra data-only sweeps.
    small_count = 0
    for r in range(args.full_rounds):
        ret = state.mcmc_sweep(
            beta=np.inf,
            niter=args.sweep_niter,
            k=args.kappa,
            edge=True,
            edge_swap=True,
            edge_multiflip=True,
            theta=True,
            theta_multiflip=True,
            sbm=use_sbm,
            xvals=True,
            tvals=False,  # avoid aggressive early theta-category collapse
            edge_mcmc_args=dict(parallel=False),
            theta_mcmc_args=dict(parallel=False),
        )
        dS = float(ret[0])
        nmoves = int(ret[1]) if len(ret) > 1 else -1

        # Protect theta with a data-only sweep after each full round.
        ret_theta = state.theta_mcmc_sweep(
            beta=np.inf,
            niter=args.theta_protect_niter,
            parallel=False,
            entropy_args=data_only_entropy_args(),
        )
        dS += float(ret_theta[0])
        nmoves += int(ret_theta[1]) if len(ret_theta) > 1 else 0

        # Only occasionally let tvals merge.
        if args.tvals_period > 0 and ((r + 1) % args.tvals_period == 0):
            ret_t = state.tvals_sweep(
                beta=np.inf,
                niter=args.tvals_niter,
                entropy_args=mdl_entropy_args(use_sbm),
            )
            dS += float(ret_t[0])
            nmoves += int(ret_t[1]) if len(ret_t) > 1 else 0

        info = extract_state_summary(state, use_sbm)
        info.update({"stage": "full", "round": r + 1, "dS": dS, "nmoves": nmoves})
        history.append(info)
        if verbose:
            print(
                f"    [{label}] full {r+1:02d}: dS={dS: .6g}  "
                f"S={info['train_entropy']: .6g}  dataS={info['train_data_negloglik']: .6g}  "
                f"E={info['edges']}  Kx={info['x_categories']}  Kt={info['t_categories']}  moves={nmoves}"
            )
            print_theta_line("      ", info)

        if abs(dS) < args.conv_tol:
            small_count += 1
        else:
            small_count = 0
        if small_count >= args.stall_rounds:
            break

    # Stage 4: optional light refine. Keep tvals rare and theta visible.
    for r in range(args.refine_rounds):
        ret_x = state.xvals_sweep(
            beta=np.inf,
            niter=args.xvals_niter,
            entropy_args=mdl_entropy_args(use_sbm),
        )
        ret_theta = state.theta_mcmc_sweep(
            beta=np.inf,
            niter=args.theta_protect_niter,
            parallel=False,
            entropy_args=data_only_entropy_args(),
        )
        dS = float(ret_x[0] + ret_theta[0])
        nmoves = int(ret_x[1] + ret_theta[1])
        if args.final_tvals:
            ret_t = state.tvals_sweep(
                beta=np.inf,
                niter=args.tvals_niter,
                entropy_args=mdl_entropy_args(use_sbm),
            )
            dS += float(ret_t[0])
            nmoves += int(ret_t[1])

        info = extract_state_summary(state, use_sbm)
        info.update({"stage": "refine", "round": r + 1, "dS": dS, "nmoves": nmoves})
        history.append(info)
        if verbose:
            print(
                f"    [{label}] refine {r+1:02d}: dS={dS: .6g}  "
                f"S={info['train_entropy']: .6g}  E={info['edges']}  Kx={info['x_categories']}  Kt={info['t_categories']}"
            )
            print_theta_line("      ", info)

    return state, history


# -----------------------------------------------------------------------------
# Fold evaluation
# -----------------------------------------------------------------------------

def run_method_on_fold(X_train: np.ndarray, X_test: np.ndarray, use_sbm: bool,
                       seed: int, args, label: str, verbose: bool = True):
    set_seed(seed)
    state, init_requested, init_actual = build_state(
        X_train,
        use_sbm=use_sbm,
        theta_bins=args.theta_bins,
        theta_clip=args.theta_clip,
    )

    if verbose:
        print(
            f"  [{label}] requested theta-init: min={init_requested['theta0_requested_min']:.4g}, "
            f"max={init_requested['theta0_requested_max']:.4g}, mean={init_requested['theta0_requested_mean']:.4g}, "
            f"std={init_requested['theta0_requested_std']:.4g}, K0={init_requested['theta0_requested_categories']}, "
            f"values={init_requested['theta0_requested_values']}"
        )
        print_theta_line(f"  [{label}] actual state theta right after build:", init_actual)

    state, history = fit_state(state, use_sbm=use_sbm, args=args, label=label, verbose=verbose)
    score_info = source_like_heldout_loglik(X_test, state, use_sbm=use_sbm)
    final = extract_state_summary(state, use_sbm)
    final_theta = state_theta_array(state)

    final.update(init_requested)
    final.update({
        "theta_after_build_min": init_actual["theta_min"],
        "theta_after_build_max": init_actual["theta_max"],
        "theta_after_build_std": init_actual["theta_std"],
        "theta_after_build_unique_count": init_actual["theta_unique_count"],
        "theta_after_build_tvals": init_actual["tvals"],
    })
    final.update(score_info)
    final.update({
        "seed": int(seed),
        "heldout_loglik_per_entry": float(score_info["heldout_loglik"] / X_test.size),
        "theta_array": final_theta.tolist(),
        "history": history,
    })
    return final


def run_cv(X: np.ndarray, method: str, args) -> Dict[str, object]:
    use_sbm = (method == "MDL+SBM")
    folds = make_folds(X.shape[1], folds=args.folds, seed=args.seed)
    fold_results: List[Dict[str, object]] = []

    total_folds = len(folds) if args.max_folds is None else min(len(folds), args.max_folds)
    for k in range(total_folds):
        test_idx = folds[k]
        train_idx = np.setdiff1d(np.arange(X.shape[1], dtype=np.int64), test_idx)
        X_train = X[:, train_idx]
        X_test = X[:, test_idx]
        seed = int(args.seed + 1000 * k + (200000 if use_sbm else 0))

        print("-" * 120)
        print(f"[{method}] fold {k+1}/{total_folds}: trainM={X_train.shape[1]}  testM={X_test.shape[1]}  seed={seed}")
        res = run_method_on_fold(X_train, X_test, use_sbm=use_sbm, seed=seed,
                                 args=args, label=f"{method}/fold{k}", verbose=True)
        res["fold"] = int(k)
        fold_results.append(res)

        print(
            f"[{method}] fold {k+1} done: heldout={res['heldout_loglik']:.6f}, "
            f"per-entry={res['heldout_loglik_per_entry']:.6f}, route={res['scoring_route']}, "
            f"E={res['edges']}, Kx={res['x_categories']}, Kt={res['t_categories']}, "
            f"theta_std={res['theta_std']:.6f}, theta_unique={res['theta_unique_count']}"
        )
        if res.get("exact_minus_explicit") is not None:
            print(f"[{method}] exact - explicit = {res['exact_minus_explicit']:.6e}")
        if res.get("graph_tool_exact_error"):
            print(f"[{method}] exact scorer error: {res['graph_tool_exact_error']}")

    vals = np.array([x["heldout_loglik"] for x in fold_results], dtype=float)
    per_entry = np.array([x["heldout_loglik_per_entry"] for x in fold_results], dtype=float)
    return {
        "method": method,
        "fold_results": fold_results,
        "mean_heldout_loglik": float(vals.mean()),
        "std_heldout_loglik": float(vals.std(ddof=0)),
        "mean_per_entry": float(per_entry.mean()),
        "std_per_entry": float(per_entry.std(ddof=0)),
    }


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Theta-reflective graph-tool 2.68 helper for Brazilian votes Fig. 3(d)."
    )
    p.add_argument(
        "--data",
        default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz",
        help="Path to votes npz file",
    )
    p.add_argument("--key", default=None, help="Optional key inside npz")
    p.add_argument("--mode", default="mdl_sbm", choices=["mdl", "mdl_sbm", "both"])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds", type=int, default=1,
                   help="Run only the first this many folds for a quick check")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--theta-bins", type=int, default=9)
    p.add_argument("--theta-clip", type=float, default=4.0)
    p.add_argument("--theta-data-rounds", type=int, default=6)
    p.add_argument("--theta-data-niter", type=int, default=30)
    p.add_argument("--edge-warmup-rounds", type=int, default=2)
    p.add_argument("--edge-warmup-niter", type=int, default=10)
    p.add_argument("--full-rounds", type=int, default=10)
    p.add_argument("--sweep-niter", type=int, default=4)
    p.add_argument("--theta-protect-niter", type=int, default=20)
    p.add_argument("--tvals-period", type=int, default=4,
                   help="Run tvals_sweep every this many full rounds; 0 disables it")
    p.add_argument("--tvals-niter", type=int, default=20)
    p.add_argument("--xvals-niter", type=int, default=20)
    p.add_argument("--refine-rounds", type=int, default=1)
    p.add_argument("--final-tvals", action="store_true",
                   help="If set, run a final tvals_sweep during refine")
    p.add_argument("--conv-tol", type=float, default=20.0)
    p.add_argument("--stall-rounds", type=int, default=3)
    p.add_argument("--kappa", type=int, default=1)
    p.add_argument("--outdir", default="out_fig3d_theta_reflective_gt268")
    return p


def _resolve_default_data_path(path: str) -> str:
    p = pathlib.Path(path)
    if p.exists():
        return str(p)
    candidates = [
        pathlib.Path.cwd() / 'votes_2007_2010_cleaned_N623_M619.npz',
        pathlib.Path(__file__).resolve().parent / 'votes_2007_2010_cleaned_N623_M619.npz',
        pathlib.Path('/mnt/data/votes_2007_2010_cleaned_N623_M619.npz'),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return path


def main() -> None:
    args = build_argparser().parse_args()
    args.data = _resolve_default_data_path(args.data)

    set_threads(args.threads)
    set_seed(args.seed)

    X = load_votes_matrix(args.data, key=args.key)
    uniq = np.unique(X)

    print("=" * 120)
    print("[graph-tool 2.68] theta-reflective Fig. 3(d) helper")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={X.shape}, unique={uniq.tolist()}")
    print(
        f"[params] mode={args.mode}, folds={args.folds}, max_folds={args.max_folds}, seed={args.seed}, "
        f"threads={args.threads}, theta_bins={args.theta_bins}, theta_clip={args.theta_clip}, "
        f"theta_data_rounds={args.theta_data_rounds}, theta_data_niter={args.theta_data_niter}, "
        f"edge_warmup_rounds={args.edge_warmup_rounds}, edge_warmup_niter={args.edge_warmup_niter}, "
        f"full_rounds={args.full_rounds}, sweep_niter={args.sweep_niter}, theta_protect_niter={args.theta_protect_niter}, "
        f"tvals_period={args.tvals_period}, tvals_niter={args.tvals_niter}, refine_rounds={args.refine_rounds}, "
        f"final_tvals={args.final_tvals}, conv_tol={args.conv_tol}, stall_rounds={args.stall_rounds}, kappa={args.kappa}"
    )

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, object] = {
        "data_path": str(args.data),
        "shape": [int(X.shape[0]), int(X.shape[1])],
        "unique_values": [int(x) for x in uniq.tolist()],
        "params": vars(args),
        "results": {},
    }

    if args.mode in ("mdl", "both"):
        print("=" * 120)
        print("[run] MDL")
        summary["results"]["MDL"] = run_cv(X, method="MDL", args=args)

    if args.mode in ("mdl_sbm", "both"):
        print("=" * 120)
        print("[run] MDL+SBM")
        summary["results"]["MDL+SBM"] = run_cv(X, method="MDL+SBM", args=args)

    json_path = outdir / "summary_fig3d_theta_reflective_gt268.json"
    npz_path = outdir / "summary_fig3d_theta_reflective_gt268.npz"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    flat = {}
    for method, res in summary["results"].items():
        flat[f"{method}_mean_heldout_loglik"] = np.array(res["mean_heldout_loglik"], dtype=np.float64)
        flat[f"{method}_std_heldout_loglik"] = np.array(res["std_heldout_loglik"], dtype=np.float64)
        flat[f"{method}_mean_per_entry"] = np.array(res["mean_per_entry"], dtype=np.float64)
        flat[f"{method}_std_per_entry"] = np.array(res["std_per_entry"], dtype=np.float64)
        flat[f"{method}_fold_heldout"] = np.array([x["heldout_loglik"] for x in res["fold_results"]], dtype=np.float64)
        flat[f"{method}_fold_edges"] = np.array([x["edges"] for x in res["fold_results"]], dtype=np.int64)
        flat[f"{method}_fold_t_categories"] = np.array([x["t_categories"] for x in res["fold_results"]], dtype=np.int64)
        flat[f"{method}_fold_theta_std"] = np.array([x["theta_std"] for x in res["fold_results"]], dtype=np.float64)
        for fold_result in res["fold_results"]:
            fold = int(fold_result["fold"])
            flat[f"{method}_fold{fold}_theta_array"] = np.asarray(fold_result["theta_array"], dtype=np.float64)

    np.savez(npz_path, **flat)

    print("=" * 120)
    print("[done]")
    print(f"[save] json -> {json_path}")
    print(f"[save] npz  -> {npz_path}")
    for method, res in summary["results"].items():
        print(
            f"[{method}] mean heldout = {res['mean_heldout_loglik']:.6f} ± {res['std_heldout_loglik']:.6f}; "
            f"mean per-entry = {res['mean_per_entry']:.6f} ± {res['std_per_entry']:.6f}"
        )


if __name__ == "__main__":
    main()
