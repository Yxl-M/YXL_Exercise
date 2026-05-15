#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
graph-tool 2.68 reproduction helper for Fig. 3(d) on the Brazilian congress
votes data, with two priorities:

1) make theta actually move and split into multiple categories, instead of
   staying collapsed at a single category;
2) score held-out data as close as possible to the graph-tool 2.68 source path
   PseudoIsingBlockState(...).get_S(), while still surviving the known dispatch
   mismatch that can happen when building a fresh held-out state from a trained
   latent graph/block-state.

Main ideas
----------
- Use PseudoIsingBlockState(..., has_zero=True), matching the zero-valued Ising
  pseudolikelihood used for votes x in {-1, 0, 1}.
- Initialize theta from empirical node biases, then quantize this initialization
  into a small number of bins so theta starts expanded rather than flat.
- Run an explicit theta-warmup stage before aggressive edge growth.
- Evaluate held-out score in two layers:
    (a) try the source-like route: build test_state and use -test_state.get_S();
    (b) if graph-tool 2.68 hits the dispatch bug, fall back to the explicit
        mathematical equivalent of the pseudolikelihood data term.

The script supports both MDL and MDL+SBM.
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

def empirical_theta_bias(X: np.ndarray, clip: float = 4.0, eps: float = 0.5) -> np.ndarray:
    """Bias-only theta initialization for the 3-state zero-valued Ising case.

    With no couplings, for a node i we have
        P(+1)/P(-1) = exp(2 theta_i),
    hence a natural plug-in estimate is
        theta_i = 0.5 * log((n_plus + eps)/(n_minus + eps)).

    This ignores zeros in the ratio but still provides a sensible sign/magnitude
    initialization for node biases.
    """
    n_plus = np.sum(X == 1, axis=1).astype(np.float64)
    n_minus = np.sum(X == -1, axis=1).astype(np.float64)
    theta = 0.5 * np.log((n_plus + eps) / (n_minus + eps))
    theta = np.clip(theta, -clip, clip)
    return theta.astype(np.float64, copy=False)


def quantize_values(x: np.ndarray, bins: int) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize x into at most `bins` distinct values using empirical quantiles."""
    x = np.asarray(x, dtype=np.float64)
    if bins <= 1 or x.size == 0:
        return np.full_like(x, float(np.mean(x)) if x.size else 0.0), np.array([float(np.mean(x)) if x.size else 0.0])

    qs = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(x, qs)
    # Make strictly increasing bin edges when possible.
    edges = np.unique(edges)
    if edges.size <= 2:
        uniq = np.unique(x)
        if uniq.size == 1:
            return np.full_like(x, uniq[0]), uniq.astype(np.float64)
        centers = uniq.astype(np.float64)
        return x.astype(np.float64), centers

    mids = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.searchsorted(edges[1:-1], x, side="right"), 0, len(mids) - 1)
    qx = mids[idx]
    return qx.astype(np.float64, copy=False), np.unique(qx)


def make_theta_property(g: gt.Graph, theta_init: np.ndarray):
    vp = g.new_vp("double")
    vp.a = np.asarray(theta_init, dtype=np.float64)
    return vp


# -----------------------------------------------------------------------------
# Source-like held-out scoring
# -----------------------------------------------------------------------------

def _log1p_2cosh_stable(z: np.ndarray) -> np.ndarray:
    a = np.abs(z)
    return a + np.log1p(np.exp(-a) + np.exp(-2.0 * a))


def explicit_pseudologlik(X_test: np.ndarray, trained_state) -> float:
    """Mathematical equivalent of -test_state.get_S() for has_zero=True.

    This computes exactly the pseudolikelihood data term encoded in the source:
        sum_{m,i} [x_im h_im - log(1 + 2 cosh(h_im))],
    with h_im = theta_i + sum_j W_ij x_jm and W_ij given by the trained latent
    graph + edge weight property map.
    """
    g = trained_state.get_graph()
    xprop = trained_state.get_x()
    theta = np.asarray(trained_state.get_theta().a, dtype=np.float64)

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
    """Try the exact graph-tool path first, then fall back if dispatch breaks.

    Most source-like route:
        test_state = PseudoIsingBlockState(X_test, g, x, theta, ...)
        heldout_ll = -test_state.get_S()

    graph-tool 2.68 may fail here with a dispatch mismatch for some block-state
    instantiations; in that case we use the mathematically equivalent explicit
    pseudolikelihood.
    """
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
            entropy_args=dict(sbm=False, xdist=False, tdist=False, density=False,
                              xl1=0, tl1=0, alpha=1, test=False, delta=0.0),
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
# State building and diagnostics
# -----------------------------------------------------------------------------

def build_state(X_train: np.ndarray, use_sbm: bool, theta_bins: int, theta_clip: float):
    g = gt.Graph(X_train.shape[0], directed=False)
    theta0_raw = empirical_theta_bias(X_train, clip=theta_clip)
    theta0, theta0_vals = quantize_values(theta0_raw, bins=theta_bins)
    theta_prop = make_theta_property(g, theta0)

    state = gt.PseudoIsingBlockState(
        X_train,
        g=g,
        theta=theta_prop,
        x=1.0,
        has_zero=True,
        nested=use_sbm,
        entropy_args=dict(delta=1e-8),
    )
    init_info = {
        "theta0_min": float(theta0.min()),
        "theta0_max": float(theta0.max()),
        "theta0_mean": float(theta0.mean()),
        "theta0_std": float(theta0.std()),
        "theta0_categories": int(len(theta0_vals)),
        "theta0_values": [float(x) for x in theta0_vals.tolist()],
    }
    return state, init_info


def extract_state_summary(state, use_sbm: bool) -> Dict[str, object]:
    theta = np.asarray(state.get_theta().a, dtype=np.float64)
    xvals = np.asarray(state.get_xvals(), dtype=np.float64)
    tvals = np.asarray(state.get_tvals(), dtype=np.float64)
    return {
        "edges": int(state.get_graph().num_edges()),
        "train_entropy": float(state.entropy(sbm=use_sbm)),
        "train_data_negloglik": float(state.get_S()),
        "x_categories": int(len(xvals)),
        "t_categories": int(len(tvals)),
        "xvals": [float(x) for x in xvals.tolist()],
        "tvals": [float(x) for x in tvals.tolist()],
        "theta_min": float(theta.min()) if theta.size else 0.0,
        "theta_max": float(theta.max()) if theta.size else 0.0,
        "theta_mean": float(theta.mean()) if theta.size else 0.0,
        "theta_std": float(theta.std()) if theta.size else 0.0,
    }


# -----------------------------------------------------------------------------
# Optimization schedule with explicit theta emphasis
# -----------------------------------------------------------------------------

def theta_warmup(state, use_sbm: bool, rounds: int, niter: int, label: str,
                 history: List[Dict[str, object]], verbose: bool) -> None:
    for r in range(rounds):
        ret1 = state.theta_mcmc_sweep(
            beta=np.inf,
            niter=niter,
            parallel=False,
            entropy_args=dict(sbm=use_sbm),
        )
        ret2 = state.tvals_sweep(
            beta=np.inf,
            niter=max(50, 10 * max(1, len(state.get_tvals()))),
            entropy_args=dict(sbm=use_sbm),
        )
        dS = float(ret1[0] + ret2[0])
        nmoves = int(ret1[1] + ret2[1])
        info = extract_state_summary(state, use_sbm)
        info.update({"stage": "theta_warmup", "round": r + 1, "dS": dS, "nmoves": nmoves})
        history.append(info)
        if verbose:
            print(
                f"    [{label}] theta-warmup {r+1:02d}: dS={dS: .6g}  "
                f"S={info['train_entropy']: .6g}  E={info['edges']}  "
                f"Kt={info['t_categories']}  theta[min,max,std]=({info['theta_min']:.4g},"
                f"{info['theta_max']:.4g},{info['theta_std']:.4g})  "
                f"tvals={info['tvals']}"
            )


def edge_warmup(state, use_sbm: bool, rounds: int, niter: int, kappa: int,
                label: str, history: List[Dict[str, object]], verbose: bool) -> None:
    for r in range(rounds):
        ret = state.edge_mcmc_sweep(
            beta=np.inf,
            niter=niter,
            k=kappa,
            parallel=False,
            entropy_args=dict(sbm=use_sbm),
        )
        dS = float(ret[0])
        nmoves = int(ret[1]) if len(ret) > 1 else -1
        info = extract_state_summary(state, use_sbm)
        info.update({"stage": "edge_warmup", "round": r + 1, "dS": dS, "nmoves": nmoves})
        history.append(info)
        if verbose:
            print(
                f"    [{label}] edge-warmup {r+1:02d}: dS={dS: .6g}  "
                f"S={info['train_entropy']: .6g}  E={info['edges']}  "
                f"Kx={info['x_categories']}  Kt={info['t_categories']}  moves={nmoves}"
            )


def fit_state(
    state,
    use_sbm: bool,
    full_rounds: int,
    sweep_niter: int,
    theta_rounds: int,
    theta_niter: int,
    edge_rounds: int,
    edge_niter: int,
    refine_rounds: int,
    conv_tol: float,
    stall_rounds: int,
    kappa: int,
    label: str,
    verbose: bool = True,
) -> Tuple[object, List[Dict[str, object]]]:
    history: List[Dict[str, object]] = []

    theta_warmup(state, use_sbm, theta_rounds, theta_niter, label, history, verbose)
    edge_warmup(state, use_sbm, edge_rounds, edge_niter, kappa, label, history, verbose)

    small_count = 0
    for r in range(full_rounds):
        ret = state.mcmc_sweep(
            beta=np.inf,
            niter=sweep_niter,
            k=kappa,
            edge=True,
            edge_swap=True,
            edge_multiflip=True,
            theta=True,
            theta_multiflip=True,
            sbm=use_sbm,
            xvals=True,
            tvals=True,
            edge_mcmc_args=dict(parallel=False),
            theta_mcmc_args=dict(parallel=False),
        )
        dS = float(ret[0])
        nmoves = int(ret[1]) if len(ret) > 1 else -1

        # Give theta extra dedicated attention each outer round.
        ret_theta = state.theta_mcmc_sweep(
            beta=np.inf,
            niter=max(1, theta_niter // 2),
            parallel=False,
            entropy_args=dict(sbm=use_sbm),
        )
        ret_tvals = state.tvals_sweep(
            beta=np.inf,
            niter=max(30, 10 * max(1, len(state.get_tvals()))),
            entropy_args=dict(sbm=use_sbm),
        )
        dS += float(ret_theta[0] + ret_tvals[0])
        nmoves += int(ret_theta[1] + ret_tvals[1])

        info = extract_state_summary(state, use_sbm)
        info.update({"stage": "full", "round": r + 1, "dS": dS, "nmoves": nmoves})
        history.append(info)
        if verbose:
            print(
                f"    [{label}] full {r+1:02d}: dS={dS: .6g}  "
                f"S={info['train_entropy']: .6g}  dataS={info['train_data_negloglik']: .6g}  "
                f"E={info['edges']}  Kx={info['x_categories']}  Kt={info['t_categories']}  "
                f"moves={nmoves}  theta[min,max,std]=({info['theta_min']:.4g},"
                f"{info['theta_max']:.4g},{info['theta_std']:.4g})"
            )

        if abs(dS) < conv_tol:
            small_count += 1
        else:
            small_count = 0
        if small_count >= stall_rounds:
            break

    for r in range(refine_rounds):
        ret_x = state.xvals_sweep(
            beta=np.inf,
            niter=max(50, 10 * max(1, len(state.get_xvals()))),
            entropy_args=dict(sbm=use_sbm),
        )
        ret_theta = state.theta_mcmc_sweep(
            beta=np.inf,
            niter=max(20, theta_niter),
            parallel=False,
            entropy_args=dict(sbm=use_sbm),
        )
        ret_t = state.tvals_sweep(
            beta=np.inf,
            niter=max(50, 10 * max(1, len(state.get_tvals()))),
            entropy_args=dict(sbm=use_sbm),
        )
        dS = float(ret_x[0] + ret_theta[0] + ret_t[0])
        nmoves = int(ret_x[1] + ret_theta[1] + ret_t[1])
        info = extract_state_summary(state, use_sbm)
        info.update({"stage": "refine", "round": r + 1, "dS": dS, "nmoves": nmoves})
        history.append(info)
        if verbose:
            print(
                f"    [{label}] refine {r+1:02d}: dS={dS: .6g}  "
                f"S={info['train_entropy']: .6g}  E={info['edges']}  "
                f"Kx={info['x_categories']}  Kt={info['t_categories']}  moves={nmoves}  "
                f"theta[min,max,std]=({info['theta_min']:.4g},{info['theta_max']:.4g},{info['theta_std']:.4g})  "
                f"tvals={info['tvals']}"
            )

    return state, history


# -----------------------------------------------------------------------------
# Fold evaluation
# -----------------------------------------------------------------------------

def run_method_on_fold(
    X_train: np.ndarray,
    X_test: np.ndarray,
    use_sbm: bool,
    seed: int,
    args,
    label: str,
    verbose: bool = True,
) -> Dict[str, object]:
    set_seed(seed)
    state, init_info = build_state(
        X_train,
        use_sbm=use_sbm,
        theta_bins=args.theta_bins,
        theta_clip=args.theta_clip,
    )
    if verbose:
        print(
            f"  [{label}] init theta: min={init_info['theta0_min']:.4g}, max={init_info['theta0_max']:.4g}, "
            f"mean={init_info['theta0_mean']:.4g}, std={init_info['theta0_std']:.4g}, "
            f"K0={init_info['theta0_categories']}, values={init_info['theta0_values']}"
        )

    state, history = fit_state(
        state=state,
        use_sbm=use_sbm,
        full_rounds=args.full_rounds,
        sweep_niter=args.sweep_niter,
        theta_rounds=args.theta_warmup_rounds,
        theta_niter=args.theta_warmup_niter,
        edge_rounds=args.edge_warmup_rounds,
        edge_niter=args.edge_warmup_niter,
        refine_rounds=args.refine_rounds,
        conv_tol=args.conv_tol,
        stall_rounds=args.stall_rounds,
        kappa=args.kappa,
        label=label,
        verbose=verbose,
    )

    score_info = source_like_heldout_loglik(X_test, state, use_sbm=use_sbm)
    final = extract_state_summary(state, use_sbm)
    final.update(init_info)
    final.update(score_info)
    final.update({
        "seed": int(seed),
        "heldout_loglik_per_entry": float(score_info["heldout_loglik"] / X_test.size),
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
            f"E={res['edges']}, Kx={res['x_categories']}, Kt={res['t_categories']}, theta_std={res['theta_std']:.6f}"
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
        description=(
            "Theta-expanded, source-like held-out scoring script for graph-tool 2.68 "
            "on Fig. 3(d) Brazilian votes data."
        )
    )
    p.add_argument(
        "--data",
        default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz",
        help="Path to votes npz file",
    )
    p.add_argument("--key", default=None, help="Optional key inside npz")
    p.add_argument("--mode", default="mdl", choices=["mdl", "mdl_sbm", "both"],
                   help="Which method(s) to run")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds", type=int, default=1,
                   help="Run only the first this many folds for a quick check")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--theta-bins", type=int, default=7,
                   help="Initial quantization bins for theta warm start")
    p.add_argument("--theta-clip", type=float, default=4.0)
    p.add_argument("--theta-warmup-rounds", type=int, default=3)
    p.add_argument("--theta-warmup-niter", type=int, default=12)
    p.add_argument("--edge-warmup-rounds", type=int, default=2)
    p.add_argument("--edge-warmup-niter", type=int, default=10)
    p.add_argument("--full-rounds", type=int, default=40)
    p.add_argument("--sweep-niter", type=int, default=6)
    p.add_argument("--refine-rounds", type=int, default=1)
    p.add_argument("--conv-tol", type=float, default=20.0)
    p.add_argument("--stall-rounds", type=int, default=3)
    p.add_argument("--kappa", type=int, default=1)
    p.add_argument("--outdir", default="out_fig3d_theta_expanded_source_like_gt268")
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
    args = build_argparser().parse_args()
    args.data = _resolve_default_data_path(args.data)
    set_threads(args.threads)
    set_seed(args.seed)

    X = load_votes_matrix(args.data, key=args.key)
    uniq = np.unique(X)

    print("=" * 120)
    print("[graph-tool 2.68] theta-expanded, source-like Fig. 3(d) helper")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={X.shape}, unique={uniq.tolist()}")
    print(
        f"[params] mode={args.mode}, folds={args.folds}, max_folds={args.max_folds}, seed={args.seed}, "
        f"threads={args.threads}, theta_bins={args.theta_bins}, theta_clip={args.theta_clip}, "
        f"theta_warmup_rounds={args.theta_warmup_rounds}, theta_warmup_niter={args.theta_warmup_niter}, "
        f"edge_warmup_rounds={args.edge_warmup_rounds}, edge_warmup_niter={args.edge_warmup_niter}, "
        f"full_rounds={args.full_rounds}, sweep_niter={args.sweep_niter}, refine_rounds={args.refine_rounds}, "
        f"conv_tol={args.conv_tol}, stall_rounds={args.stall_rounds}, kappa={args.kappa}"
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

    json_path = outdir / "summary_fig3d_theta_expanded_source_like_gt268.json"
    npz_path = outdir / "summary_fig3d_theta_expanded_source_like_gt268.npz"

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
