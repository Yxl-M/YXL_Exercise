#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Quick one-fold diagnostic runner for PRX 2025 Fig.3 MDL+SBM on Brazilian votes.

Purpose:
- run ONLY one CV fold (default: fold 1 of 5)
- run ONLY one restart
- compare held-out scores using two theta extraction routes:
    1) state.get_theta()
    2) state.get_tvals()[state.get_t()]
- keep the model/inference settings close to the faithful MDL+SBM script
  while staying much faster for debugging.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
import graph_tool.all as gt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Quick one-fold MDL+SBM diagnostic with theta comparison."
    )
    p.add_argument(
        "--data",
        default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz",
        help="Path to votes_2007_2010_cleaned_N623_M619.npz",
    )
    p.add_argument("--outdir", default="out_fig3_mdl_sbm_onefold_quickcheck")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold-index", type=int, default=0, help="0-based fold index")
    p.add_argument("--max-outer-rounds", type=int, default=40)
    p.add_argument("--sweep-niter", type=int, default=8)
    p.add_argument("--conv-abs-delta", type=float, default=1e-4)
    p.add_argument("--stall-rounds", type=int, default=4)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--progress-every", type=int, default=1)
    p.add_argument("--no-sbm", action="store_true", help="Run MDL-noSBM instead")
    return p.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_votes(path: str) -> np.ndarray:
    data = np.load(path)
    if "X" in data:
        X = data["X"]
    elif "votes" in data:
        X = data["votes"]
    else:
        keys = list(data.keys())
        raise KeyError(f"Could not find X/votes array in npz. Keys = {keys}")
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={X.shape}")
    return X.astype(np.int8)


def make_column_folds(m: int, k: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(m)
    parts = np.array_split(perm, k)
    return [np.asarray(p, dtype=np.int64) for p in parts]


def prop_to_numpy(prop: Any, n: Optional[int] = None, default_scalar: Optional[float] = None) -> np.ndarray:
    if prop is None:
        if n is None:
            if default_scalar is None:
                raise RuntimeError("Property is None.")
            return np.asarray([default_scalar], dtype=np.float64)
        if default_scalar is None:
            raise RuntimeError("Property is None and no default_scalar was provided.")
        return np.full(int(n), float(default_scalar), dtype=np.float64)

    if hasattr(prop, "a"):
        arr = np.asarray(prop.a)
    elif hasattr(prop, "fa"):
        arr = np.asarray(prop.fa)
    else:
        try:
            arr = np.asarray(list(prop))
        except Exception:
            arr = np.asarray(prop)

    if arr.ndim == 0:
        scalar = arr.item()
        if scalar is None:
            if default_scalar is None:
                raise RuntimeError("Scalar property is None and no default_scalar was provided.")
            scalar = default_scalar
        if n is None:
            return np.asarray([scalar], dtype=np.float64)
        return np.full(int(n), float(scalar), dtype=np.float64)

    if arr.dtype == object and arr.size == 1 and arr.reshape(-1)[0] is None:
        if default_scalar is None:
            raise RuntimeError("Object property contains only None and no default_scalar was provided.")
        if n is None:
            return np.asarray([default_scalar], dtype=np.float64)
        return np.full(int(n), float(default_scalar), dtype=np.float64)

    if n is not None and arr.shape[0] != n:
        if arr.size == 1:
            scalar = arr.reshape(-1)[0]
            if scalar is None:
                if default_scalar is None:
                    raise RuntimeError("Scalar property is None and no default_scalar was provided.")
                scalar = default_scalar
            return np.full(int(n), float(scalar), dtype=np.float64)
        raise RuntimeError(f"property length mismatch: got {arr.shape[0]}, expected {n}")

    return np.asarray(arr, dtype=np.float64)

def _try_get_tvals(state) -> Optional[np.ndarray]:
    for getter_name, getter_args in (("get_tvals", ()), ("get_tvals", (0,))):
        try:
            vals = getattr(state, getter_name)(*getter_args)
            vals = np.asarray(prop_to_numpy(vals), dtype=np.float64).reshape(-1)
            if np.all(np.isfinite(vals)):
                return vals
        except Exception:
            continue
    return None


def _try_get_tindex(state, n: int) -> Optional[np.ndarray]:
    for getter_name, getter_args in (("get_t", ()), ("get_t", (0,))):
        try:
            tind = getattr(state, getter_name)(*getter_args)
            tind = np.asarray(prop_to_numpy(tind, n=n, default_scalar=0.0), dtype=int).reshape(n)
            return tind
        except Exception:
            continue
    return None


def extract_theta_candidates(state, n: int) -> Dict[str, Tuple[np.ndarray, str]]:
    out: Dict[str, Tuple[np.ndarray, str]] = {}

    try:
        theta = prop_to_numpy(state.get_theta(), n=n, default_scalar=0.0).reshape(n)
        if np.all(np.isfinite(theta)):
            out["get_theta"] = (theta.astype(np.float64), "graph_tool.get_theta()")
    except Exception:
        pass

    tvals = _try_get_tvals(state)
    tind = _try_get_tindex(state, n=n)
    if tvals is not None:
        tvals = np.asarray(tvals, dtype=np.float64).reshape(-1)
        if tvals.size == 1:
            theta = np.full(n, float(tvals[0]), dtype=np.float64)
            if np.all(np.isfinite(theta)):
                out["tvals_scalar"] = (theta, "graph_tool.get_tvals() scalar broadcast")
        elif tind is not None:
            if tind.min() < 0 or tind.max() >= tvals.size:
                raise RuntimeError(
                    f"theta category indices out of bounds: min={tind.min()}, max={tind.max()}, Kt={tvals.size}"
                )
            theta = np.asarray(tvals[tind], dtype=np.float64)
            if np.all(np.isfinite(theta)):
                out["tvals[t]"] = (theta, "graph_tool.get_tvals()[graph_tool.get_t()]")

    if not out:
        raise RuntimeError("Could not extract any usable theta candidate from graph-tool. Both get_theta() and get_tvals()/get_t() failed on this state.")
    return out


def get_weight_categories(state) -> np.ndarray:
    try:
        xvals = prop_to_numpy(state.get_xvals())
        return np.asarray(xvals, dtype=np.float64).reshape(-1)
    except Exception:
        return np.asarray([], dtype=np.float64)


def get_theta_categories(state) -> np.ndarray:
    vals = _try_get_tvals(state)
    if vals is None:
        return np.asarray([], dtype=np.float64)
    return np.asarray(vals, dtype=np.float64).reshape(-1)


def parse_mcmc_ret(ret: Any) -> Tuple[float, int]:
    if isinstance(ret, tuple):
        if len(ret) == 2:
            dS, nmoves = ret
            return float(dS), int(nmoves)
        if len(ret) >= 3:
            dS, _nattempts, nmoves = ret[:3]
            return float(dS), int(nmoves)
    raise RuntimeError(f"Unexpected mcmc_sweep() return value: {ret!r}")


def build_state(X_train: np.ndarray, use_sbm: bool):
    entropy_args = dict(
        latent_edges=True,
        sbm=bool(use_sbm),
        xdist=True,
        tdist=[True],
        active=True,
    )
    state = gt.PseudoIsingBlockState(
        X_train,
        has_zero=True,
        directed=False,
        self_loops=False,
        nested=bool(use_sbm),
        latent_edges=True,
        sbm=bool(use_sbm),
        xdist=True,
        tdist=[True],
        entropy_args=entropy_args,
    )
    state.update_entropy_args(**entropy_args)
    return state


def fit_single_run(
    X_train: np.ndarray,
    use_sbm: bool,
    seed: int,
    max_outer_rounds: int,
    sweep_niter: int,
    conv_abs_delta: float,
    stall_rounds: int,
    kappa: float,
    progress_every: int,
    label: str,
):
    gt.seed_rng(seed)
    np.random.seed(seed)

    state = build_state(X_train, use_sbm=use_sbm)
    history: List[Dict[str, Any]] = []
    prev_S = float(state.entropy())
    stall = 0

    for outer in range(1, max_outer_rounds + 1):
        ret = state.mcmc_sweep(
            beta=np.inf,
            niter=sweep_niter,
            k=kappa,
            edge=1.0,
            edge_swap=1.0,
            edge_multiflip=1.0,
            theta=1.0,
            theta_multiflip=1.0,
            xvals=1.0,
            tvals=1.0,
        )
        dS, nmoves = parse_mcmc_ret(ret)
        cur_S = float(state.entropy())

        g = state.get_graph()
        e = int(g.num_edges())
        try:
            bs = state.get_bs()
            b = int(len(np.unique(np.asarray(bs[0])))) if isinstance(bs, (list, tuple)) else int(len(np.unique(np.asarray(bs))))
        except Exception:
            try:
                b = int(len(np.unique(prop_to_numpy(state.get_b()))))
            except Exception:
                b = -1

        kx = int(max(1, get_weight_categories(state).size))
        kt = int(max(1, get_theta_categories(state).size))

        rec = dict(round=outer, dS=float(dS), S=float(cur_S), E=e, B=b, Kx=kx, Kt=kt, nmoves=int(nmoves))
        history.append(rec)

        if progress_every > 0 and (outer % progress_every == 0 or outer == 1 or outer == max_outer_rounds):
            print(
                f"    [{label}] round {outer:02d}: dS={dS: .6g}  S={cur_S: .6g}  E={e}  B={b}  Kx={kx}  Kt={kt}  nmoves={nmoves}",
                flush=True,
            )

        if abs(dS) < conv_abs_delta or abs(prev_S - cur_S) < conv_abs_delta:
            stall += 1
        else:
            stall = 0
        prev_S = cur_S
        if stall >= stall_rounds:
            break

    return state, history


def state_to_sparse_W(state, n: int) -> sparse.csr_matrix:
    g = state.get_graph()
    x = state.get_x()
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = float(x[e])
        rows.extend((u, v))
        cols.extend((v, u))
        vals.extend((w, w))
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def heldout_log_pseudolikelihood_zero_ising(
    X_test: np.ndarray,
    W_csr: sparse.csr_matrix,
    theta: np.ndarray,
) -> Tuple[float, float]:
    fields = W_csr @ X_test
    fields = np.asarray(fields, dtype=np.float64)
    fields += theta[:, None]

    ll = X_test * fields - np.log1p(2.0 * np.cosh(fields))
    total = float(np.sum(ll))
    mean_per_entry = float(np.mean(ll))
    return total, mean_per_entry


def main() -> None:
    args = parse_args()
    use_sbm = not args.no_sbm
    out_dir = ensure_dir(Path(args.outdir))

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(args.threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(args.threads)

    X = load_votes(args.data)
    N, M = X.shape
    folds = make_column_folds(M, args.folds, args.seed)
    if args.fold_index < 0 or args.fold_index >= len(folds):
        raise ValueError(f"fold_index must be in [0, {len(folds)-1}]")

    test_cols = folds[args.fold_index]
    train_mask = np.ones(M, dtype=bool)
    train_mask[test_cols] = False
    train_cols = np.where(train_mask)[0]

    X_train = X[:, train_cols]
    X_test = X[:, test_cols]

    print("=" * 100, flush=True)
    print("[One-fold quickcheck] MDL{} on Brazilian congress votes".format("+SBM" if use_sbm else "-noSBM"), flush=True)
    print(f"[data] path={args.data}", flush=True)
    print(f"[data] X.shape={X.shape}, unique={np.unique(X)}", flush=True)
    print(
        f"[params] seed={args.seed}, threads={args.threads}, folds={args.folds}, fold_index={args.fold_index}, "
        f"max_outer_rounds={args.max_outer_rounds}, sweep_niter={args.sweep_niter}, "
        f"conv_abs_delta={args.conv_abs_delta}, stall_rounds={args.stall_rounds}, kappa={args.kappa}",
        flush=True,
    )
    print(f"[split] trainM={X_train.shape[1]} testM={X_test.shape[1]}", flush=True)

    run_seed = args.seed * 100003 + (args.fold_index + 1) * 7919
    print(f"[run] seed={run_seed}", flush=True)
    t0 = time.time()
    state, history = fit_single_run(
        X_train=X_train,
        use_sbm=use_sbm,
        seed=run_seed,
        max_outer_rounds=args.max_outer_rounds,
        sweep_niter=args.sweep_niter,
        conv_abs_delta=args.conv_abs_delta,
        stall_rounds=args.stall_rounds,
        kappa=args.kappa,
        progress_every=args.progress_every,
        label=f"fold{args.fold_index+1}",
    )
    fit_time = time.time() - t0

    W_csr = state_to_sparse_W(state, n=N)
    theta_candidates = extract_theta_candidates(state, n=N)

    weight_vals = get_weight_categories(state)
    theta_vals = get_theta_categories(state)
    negative_weights = int(np.sum(weight_vals < 0.0))
    final_E = int(state.get_graph().num_edges())

    try:
        bs = state.get_bs()
        final_B = int(len(np.unique(np.asarray(bs[0])))) if isinstance(bs, (list, tuple)) else int(len(np.unique(np.asarray(bs))))
    except Exception:
        try:
            final_B = int(len(np.unique(prop_to_numpy(state.get_b()))))
        except Exception:
            final_B = -1

    print("-" * 100, flush=True)
    print(
        f"[fit done] fit_time={fit_time:.1f}s E={final_E} B={final_B} Kx={max(1, weight_vals.size)} Kt={max(1, theta_vals.size)} neg_weights={negative_weights}",
        flush=True,
    )
    if weight_vals.size:
        print(f"[xvals] {weight_vals.tolist()}", flush=True)
    if theta_vals.size:
        print(f"[tvals] {theta_vals.tolist()}", flush=True)

    theta_compare: Dict[str, Any] = {}
    for key, (theta_vec, src_desc) in theta_candidates.items():
        total_ll, mean_ll = heldout_log_pseudolikelihood_zero_ising(X_test, W_csr, theta_vec)
        rec = {
            "source_desc": src_desc,
            "heldout_total_log_pseudolikelihood": float(total_ll),
            "heldout_mean_log_pseudolikelihood_per_entry": float(mean_ll),
            "theta_min": float(np.min(theta_vec)),
            "theta_max": float(np.max(theta_vec)),
            "theta_mean": float(np.mean(theta_vec)),
            "theta_std": float(np.std(theta_vec)),
            "n_zero_theta": int(np.sum(np.isclose(theta_vec, 0.0))),
        }
        theta_compare[key] = rec
        print(
            f"[theta compare] {key:<12s} total_ll={total_ll:.6f} per_entry={mean_ll:.8f} "
            f"std={rec['theta_std']:.8f} zeros={rec['n_zero_theta']}",
            flush=True,
        )

    summary = {
        "mode": "MDL+SBM" if use_sbm else "MDL-noSBM",
        "data_path": args.data,
        "seed": args.seed,
        "run_seed": run_seed,
        "threads": args.threads,
        "folds": args.folds,
        "fold_index": args.fold_index,
        "train_cols": train_cols.tolist(),
        "test_cols": test_cols.tolist(),
        "trainM": int(X_train.shape[1]),
        "testM": int(X_test.shape[1]),
        "fit_time_sec": float(fit_time),
        "final_E": final_E,
        "final_B": final_B,
        "final_Kx": int(max(1, weight_vals.size)),
        "final_Kt": int(max(1, theta_vals.size)),
        "negative_weights": negative_weights,
        "xvals": weight_vals.tolist(),
        "tvals": theta_vals.tolist(),
        "theta_compare": theta_compare,
        "history": history,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "onefold_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[save] {(out_dir / 'onefold_summary.json').resolve()}", flush=True)


if __name__ == "__main__":
    main()
