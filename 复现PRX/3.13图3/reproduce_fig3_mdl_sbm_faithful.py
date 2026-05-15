#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Faithful reproduction script for Peixoto PRX 2025 Fig. 3 MDL(+SBM) experiment
on the Brazilian congress votes data, targeting graph-tool 2.98.

What this script reproduces more faithfully than the earlier "fixed2" version:
1) full-data MDL(+SBM) fit, because Fig. 3(a,c) is a full-data reconstruction;
2) fivefold held-out pseudolikelihood, because Fig. 3(d) evaluates predictive performance;
3) no silent theta=zeros fallback: theta is reconstructed from categories if needed;
4) optional multiple restarts, because the MDL objective is nonconvex;
5) direct paper anchors are reported: E, B, Kx, Kt, sign pattern of weights.

Paper anchors to check for Fig. 3 MDL+SBM on votes data:
- N = 623, M = 619
- full-data MDL edge count around E = 1540
- MDL+SBM edge weights are only positive and split into three categories
- panel (d) uses fivefold held-out likelihood, with MDL+SBM outperforming L1 and MDL-noSBM

Notes:
- Exact bitwise equality with the paper is generally unrealistic without the authors' exact
  random seeds, implementation version, and internal stopping schedule.
- This script removes the known fidelity-breaking shortcuts from the earlier version and is a
  much better match to the paper's setup.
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

try:
    import graph_tool.all as gt
except Exception as e:
    raise RuntimeError("Please run this script inside your graph-tool 2.98 environment.") from e


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Faithful reproduction of Peixoto PRX 2025 Fig. 3 MDL(+SBM) on the Brazilian votes data. "
            "Runs both the full-data fit (for Fig. 3a/c anchors) and the fivefold held-out evaluation "
            "(for Fig. 3d)."
        )
    )
    p.add_argument(
        "--data",
        type=str,
        default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz",
        help="Path to votes_2007_2010_cleaned_N623_M619.npz",
    )
    p.add_argument("--out-dir", type=str, default="out_fig3_mdl_sbm_faithful")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--folds", type=int, default=5)

    p.add_argument("--max-outer-rounds", type=int, default=80)
    p.add_argument("--sweep-niter", type=int, default=12)
    p.add_argument("--conv-abs-delta", type=float, default=1e-4)
    p.add_argument("--stall-rounds", type=int, default=4)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--progress-every", type=int, default=1)

    p.add_argument("--cv-restarts", type=int, default=2,
                   help="Random restarts per CV fold; keep the fit with lowest final description length.")
    p.add_argument("--full-restarts", type=int, default=4,
                   help="Random restarts for the full-data fit; keep the fit with lowest final description length.")

    p.add_argument("--no-cv", action="store_true",
                   help="Skip the fivefold held-out evaluation and run only the full-data fit.")
    p.add_argument("--no-full-fit", action="store_true",
                   help="Skip the full-data fit and run only the fivefold held-out evaluation.")
    p.add_argument("--no-sbm", action="store_true",
                   help="Turn off the SBM prior. Useful for reproducing the MDL-noSBM line from Fig. 3(d).")
    p.add_argument("--save-fold-models", action="store_true",
                   help="Save each CV fold model as a sparse NPZ file.")
    return p.parse_args()


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def stable_log_1_plus_2cosh(h: np.ndarray) -> np.ndarray:
    a = np.abs(h)
    return a + np.log1p(np.exp(-a) + np.exp(-2.0 * a))


def heldout_log_pseudolikelihood_zero_ising(
    X_test: np.ndarray,
    W_csr: sparse.csr_matrix,
    theta: np.ndarray,
) -> Tuple[float, float]:
    Xf = np.asarray(X_test, dtype=np.float64)
    h = W_csr @ Xf
    h += theta[:, None]
    ll_mat = Xf * h - stable_log_1_plus_2cosh(h)
    total_ll = float(ll_mat.sum())
    mean_ll = float(total_ll / Xf.size)
    return total_ll, mean_ll


def make_column_folds(M: int, K: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    chunks = np.array_split(perm, K)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(M)
    for test_idx in chunks:
        test_idx = np.sort(np.asarray(test_idx, dtype=np.int32))
        train_mask = np.ones(M, dtype=bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask].astype(np.int32)
        folds.append((train_idx, test_idx))
    return folds


def prop_to_numpy(pm: Any, n: Optional[int] = None, default_scalar: float = 0.0) -> np.ndarray:
    if pm is None:
        if n is None:
            return np.asarray([default_scalar], dtype=np.float64)
        return np.full(n, default_scalar, dtype=np.float64)

    if hasattr(pm, "a"):
        arr = np.asarray(pm.a)
    elif hasattr(pm, "fa"):
        arr = np.asarray(pm.fa)
    else:
        try:
            arr = np.asarray(list(pm))
        except Exception:
            arr = np.asarray(pm)

    if arr.ndim == 0:
        scalar = arr.item()
        if scalar is None:
            scalar = default_scalar
        if n is None:
            return np.asarray([float(scalar)], dtype=np.float64)
        return np.full(n, float(scalar), dtype=np.float64)

    if arr.dtype == object and arr.size == 1 and arr.reshape(-1)[0] is None:
        if n is None:
            return np.asarray([default_scalar], dtype=np.float64)
        return np.full(n, default_scalar, dtype=np.float64)

    if n is not None and arr.shape[0] != n:
        if arr.size == 1:
            return np.full(n, float(arr.reshape(-1)[0]), dtype=np.float64)
        raise ValueError(f"property map length mismatch: got {arr.shape[0]}, expected {n}")

    return np.asarray(arr, dtype=np.float64)


def get_num_blocks_from_state(state) -> int:
    n = state.get_graph().num_vertices()
    try:
        bs = state.get_block_state()
        if hasattr(bs, "levels") and len(bs.levels) > 0:
            base = bs.levels[0]
            b = prop_to_numpy(base.get_blocks(), n=n)
            return int(np.unique(b.astype(np.int64)).size)
        b = prop_to_numpy(bs.get_blocks(), n=n)
        return int(np.unique(b.astype(np.int64)).size)
    except Exception:
        return -1


def _try_get_tvals(state) -> Optional[np.ndarray]:
    for getter in (
        lambda: state.get_tvals(),
        lambda: state.get_tvals(0),
    ):
        try:
            vals = prop_to_numpy(getter())
            if vals.size > 0 and np.all(np.isfinite(vals)):
                return vals.astype(np.float64)
        except Exception:
            pass
    return None


def _try_get_tindex(state, n: int) -> Optional[np.ndarray]:
    for getter in (
        lambda: state.get_t(),
        lambda: state.get_t(0),
    ):
        try:
            t = prop_to_numpy(getter(), n=n)
            t = np.asarray(np.rint(t), dtype=np.int64).reshape(n)
            return t
        except Exception:
            pass
    return None


def extract_theta_strict(state, n: int) -> Tuple[np.ndarray, str]:
    # First try direct per-node theta.
    try:
        theta = prop_to_numpy(state.get_theta(), n=n, default_scalar=0.0).reshape(n)
        if np.all(np.isfinite(theta)):
            return theta.astype(np.float64), "get_theta"
    except Exception:
        pass

    # Then reconstruct theta from node-category assignments and category values.
    tvals = _try_get_tvals(state)
    tind = _try_get_tindex(state, n=n)
    if tvals is not None and tind is not None:
        if tvals.ndim == 0 or tvals.size == 1:
            theta = np.full(n, float(np.asarray(tvals).reshape(-1)[0]), dtype=np.float64)
            return theta, "tvals_scalar"
        if tind.min() < 0 or tind.max() >= tvals.size:
            raise RuntimeError(
                f"theta category indices out of bounds: min={tind.min()}, max={tind.max()}, Kt={tvals.size}"
            )
        theta = np.asarray(tvals[tind], dtype=np.float64)
        if np.all(np.isfinite(theta)):
            return theta, "tvals[t]"

    raise RuntimeError(
        "Could not extract theta faithfully. Refusing to silently use zeros, because that breaks the paper setup."
    )


def state_to_sparse_W_and_theta(state, n: int) -> Tuple[sparse.csr_matrix, np.ndarray, str]:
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

    W = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    theta, theta_source = extract_theta_strict(state, n)
    return W, theta, theta_source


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
    best_S = prev_S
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
            sbm=1.0 if use_sbm else 0.0,
            xvals=1.0,
            tvals=1.0,
            verbose=False,
        )
        dS, nmoves = parse_mcmc_ret(ret)
        cur_S = float(state.entropy())
        E = int(state.get_graph().num_edges())
        B = get_num_blocks_from_state(state)
        Kx = int(get_weight_categories(state).size)
        Kt = int(get_theta_categories(state).size)

        rec = {
            "outer": outer,
            "dS": dS,
            "S": cur_S,
            "nmoves": nmoves,
            "E": E,
            "B": B,
            "Kx": Kx,
            "Kt": Kt,
        }
        history.append(rec)

        if progress_every > 0 and (outer % progress_every == 0 or outer == 1):
            print(
                f"    [{label}] round {outer:02d}: dS={dS: .6g}  S={cur_S: .6g}  "
                f"E={E}  B={B}  Kx={Kx}  Kt={Kt}  nmoves={nmoves}",
                flush=True,
            )

        improved = (best_S - cur_S) > conv_abs_delta
        if improved:
            best_S = cur_S
            stall = 0
        else:
            stall += 1
        prev_S = cur_S

        if stall >= stall_rounds:
            print(f"    [{label}] stop after {stall} non-improving outer rounds", flush=True)
            break

    return state, history


def fit_best_of_restarts(
    X_train: np.ndarray,
    use_sbm: bool,
    base_seed: int,
    n_restarts: int,
    max_outer_rounds: int,
    sweep_niter: int,
    conv_abs_delta: float,
    stall_rounds: int,
    kappa: float,
    progress_every: int,
    label_prefix: str,
):
    best_state = None
    best_history: List[Dict[str, Any]] = []
    best_S = math.inf
    best_restart = -1

    for r in range(1, n_restarts + 1):
        seed = int(base_seed + 10007 * r)
        label = f"{label_prefix}/restart{r}"
        print(f"  [{label}] seed={seed}", flush=True)
        t0 = time.time()
        state, hist = fit_single_run(
            X_train=X_train,
            use_sbm=use_sbm,
            seed=seed,
            max_outer_rounds=max_outer_rounds,
            sweep_niter=sweep_niter,
            conv_abs_delta=conv_abs_delta,
            stall_rounds=stall_rounds,
            kappa=kappa,
            progress_every=progress_every,
            label=label,
        )
        fit_sec = time.time() - t0
        final_S = float(hist[-1]["S"]) if hist else float(state.entropy())
        E = int(state.get_graph().num_edges())
        B = get_num_blocks_from_state(state)
        Kx = int(get_weight_categories(state).size)
        Kt = int(get_theta_categories(state).size)
        print(
            f"  [{label}] done: final_S={final_S:.6f}  E={E}  B={B}  Kx={Kx}  Kt={Kt}  fit_time={fit_sec:.1f}s",
            flush=True,
        )

        if final_S < best_S:
            best_S = final_S
            best_state = state
            best_history = hist
            best_restart = r

    if best_state is None:
        raise RuntimeError("No successful restart completed.")

    return best_state, best_history, best_restart, best_S


def summarize_model(state, N: int) -> Dict[str, Any]:
    W_csr, theta, theta_source = state_to_sparse_W_and_theta(state, n=N)
    coo = W_csr.tocoo()
    edge_weights = np.asarray(coo.data, dtype=np.float64)
    undirected_weights = edge_weights[::2] if edge_weights.size > 0 else np.asarray([], dtype=np.float64)
    xvals = get_weight_categories(state)
    tvals = get_theta_categories(state)

    summary = {
        "E": int(state.get_graph().num_edges()),
        "B": int(get_num_blocks_from_state(state)),
        "Kx": int(xvals.size),
        "Kt": int(tvals.size),
        "theta_source": theta_source,
        "xvals": xvals.tolist(),
        "tvals": tvals.tolist(),
        "min_weight": float(np.min(undirected_weights)) if undirected_weights.size else 0.0,
        "max_weight": float(np.max(undirected_weights)) if undirected_weights.size else 0.0,
        "n_negative_weights": int(np.sum(undirected_weights < 0)),
        "n_positive_weights": int(np.sum(undirected_weights > 0)),
        "n_zero_theta": int(np.sum(np.isclose(theta, 0.0))),
        "theta_min": float(np.min(theta)),
        "theta_max": float(np.max(theta)),
        "theta_mean": float(np.mean(theta)),
    }
    return summary


def save_sparse_model(path: Path, state, N: int) -> None:
    W_csr, theta, _ = state_to_sparse_W_and_theta(state, n=N)
    coo = W_csr.tocoo()
    np.savez(
        path,
        rows=coo.row.astype(np.int32),
        cols=coo.col.astype(np.int32),
        vals=coo.data.astype(np.float64),
        shape=np.array(W_csr.shape, dtype=np.int32),
        theta=theta.astype(np.float64),
    )


def run_full_fit(X: np.ndarray, args: argparse.Namespace, out_dir: Path, use_sbm: bool) -> Dict[str, Any]:
    N, M = X.shape
    print("\n" + "=" * 100)
    print(f"[FULL FIT] {'MDL+SBM' if use_sbm else 'MDL-noSBM'} on all data", flush=True)

    state, hist, best_restart, best_S = fit_best_of_restarts(
        X_train=X,
        use_sbm=use_sbm,
        base_seed=args.seed * 100000 + 17,
        n_restarts=max(1, args.full_restarts),
        max_outer_rounds=args.max_outer_rounds,
        sweep_niter=args.sweep_niter,
        conv_abs_delta=args.conv_abs_delta,
        stall_rounds=args.stall_rounds,
        kappa=args.kappa,
        progress_every=args.progress_every,
        label_prefix="full",
    )

    model_summary = summarize_model(state, N=N)
    model_summary.update({
        "best_restart": int(best_restart),
        "final_joint_description_length": float(best_S),
        "history": hist,
        "N": int(N),
        "M": int(M),
        "paper_anchor_E": 1540 if use_sbm else None,
        "paper_anchor_positive_three_categories": bool(use_sbm),
    })

    save_sparse_model(out_dir / "full_model.npz", state, N=N)
    with open(out_dir / "full_fit_summary.json", "w", encoding="utf-8") as f:
        json.dump(model_summary, f, ensure_ascii=False, indent=2)

    print(
        f"[FULL FIT DONE] E={model_summary['E']}  B={model_summary['B']}  Kx={model_summary['Kx']}  "
        f"Kt={model_summary['Kt']}  neg_weights={model_summary['n_negative_weights']}  "
        f"xvals={model_summary['xvals']}",
        flush=True,
    )
    return model_summary


def run_cv(X: np.ndarray, args: argparse.Namespace, out_dir: Path, use_sbm: bool) -> Dict[str, Any]:
    N, M = X.shape
    folds = make_column_folds(M, args.folds, args.seed)

    split_path = out_dir / f"splits_{args.folds}fold_seed{args.seed}.npz"
    np.savez(
        split_path,
        train=np.array([tr for tr, _ in folds], dtype=object),
        test=np.array([te for _, te in folds], dtype=object),
    )
    print(f"[save] splits -> {split_path}", flush=True)

    fold_results: List[Dict[str, Any]] = []
    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        X_train = X[:, train_idx]
        X_test = X[:, test_idx]
        print("\n" + "-" * 100)
        print(
            f"[CV fold {fold_id}/{args.folds}] trainM={X_train.shape[1]}  testM={X_test.shape[1]}  "
            f"mode={'MDL+SBM' if use_sbm else 'MDL-noSBM'}",
            flush=True,
        )

        state, hist, best_restart, best_S = fit_best_of_restarts(
            X_train=X_train,
            use_sbm=use_sbm,
            base_seed=args.seed * 100000 + 1000 * fold_id,
            n_restarts=max(1, args.cv_restarts),
            max_outer_rounds=args.max_outer_rounds,
            sweep_niter=args.sweep_niter,
            conv_abs_delta=args.conv_abs_delta,
            stall_rounds=args.stall_rounds,
            kappa=args.kappa,
            progress_every=args.progress_every,
            label_prefix=f"cv{fold_id}",
        )

        W_csr, theta, theta_source = state_to_sparse_W_and_theta(state, n=N)
        total_ll, mean_ll = heldout_log_pseudolikelihood_zero_ising(X_test, W_csr, theta)
        model_summary = summarize_model(state, N=N)

        fold_result = {
            "fold": int(fold_id),
            "train_M": int(X_train.shape[1]),
            "test_M": int(X_test.shape[1]),
            "best_restart": int(best_restart),
            "final_joint_description_length": float(best_S),
            "heldout_total_log_pseudolikelihood": float(total_ll),
            "heldout_mean_log_pseudolikelihood_per_entry": float(mean_ll),
            "theta_source": theta_source,
            "history": hist,
        }
        fold_result.update(model_summary)
        fold_results.append(fold_result)

        print(
            f"[CV fold {fold_id}] heldout_total_ll={total_ll:.6f}  heldout_per_entry={mean_ll:.8f}  "
            f"E={fold_result['E']}  B={fold_result['B']}  Kx={fold_result['Kx']}  "
            f"neg_weights={fold_result['n_negative_weights']}",
            flush=True,
        )

        if args.save_fold_models:
            save_sparse_model(out_dir / f"fold_{fold_id}_model.npz", state, N=N)

    total_scores = np.asarray([r["heldout_total_log_pseudolikelihood"] for r in fold_results], dtype=np.float64)
    mean_scores = np.asarray([r["heldout_mean_log_pseudolikelihood_per_entry"] for r in fold_results], dtype=np.float64)
    Es = np.asarray([r["E"] for r in fold_results], dtype=np.float64)
    Bs = np.asarray([r["B"] for r in fold_results], dtype=np.float64)
    Kxs = np.asarray([r["Kx"] for r in fold_results], dtype=np.float64)
    negs = np.asarray([r["n_negative_weights"] for r in fold_results], dtype=np.float64)

    summary = {
        "mode": "MDL+SBM" if use_sbm else "MDL-noSBM",
        "data_path": args.data,
        "N": int(N),
        "M": int(M),
        "seed": int(args.seed),
        "n_folds": int(args.folds),
        "cv_restarts": int(args.cv_restarts),
        "mean_heldout_total_log_pseudolikelihood": float(total_scores.mean()),
        "std_heldout_total_log_pseudolikelihood": float(total_scores.std(ddof=1)) if len(total_scores) > 1 else 0.0,
        "mean_heldout_mean_log_pseudolikelihood_per_entry": float(mean_scores.mean()),
        "std_heldout_mean_log_pseudolikelihood_per_entry": float(mean_scores.std(ddof=1)) if len(mean_scores) > 1 else 0.0,
        "mean_E": float(Es.mean()),
        "std_E": float(Es.std(ddof=1)) if len(Es) > 1 else 0.0,
        "mean_B": float(Bs.mean()),
        "std_B": float(Bs.std(ddof=1)) if len(Bs) > 1 else 0.0,
        "mean_Kx": float(Kxs.mean()),
        "mean_negative_weights": float(negs.mean()),
        "fold_results": fold_results,
    }

    with open(out_dir / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    txt_path = out_dir / "cv_summary.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"{summary['mode']} fivefold held-out summary\n")
        f.write(f"data={args.data}\n")
        f.write(f"shape={X.shape}\n")
        f.write(f"folds={args.folds}, seed={args.seed}, cv_restarts={args.cv_restarts}\n\n")
        f.write("fold\theldout_total_ll\theldout_per_entry\tE\tB\tKx\tneg_weights\n")
        for r in fold_results:
            f.write(
                f"{r['fold']}\t{r['heldout_total_log_pseudolikelihood']:.12f}\t"
                f"{r['heldout_mean_log_pseudolikelihood_per_entry']:.12f}\t{r['E']}\t{r['B']}\t"
                f"{r['Kx']}\t{r['n_negative_weights']}\n"
            )
        f.write("\n")
        f.write(f"mean total held-out log-pseudolikelihood = {summary['mean_heldout_total_log_pseudolikelihood']:.12f}\n")
        f.write(f"std  total held-out log-pseudolikelihood = {summary['std_heldout_total_log_pseudolikelihood']:.12f}\n")
        f.write(f"mean per-entry held-out log-pseudolikelihood = {summary['mean_heldout_mean_log_pseudolikelihood_per_entry']:.12f}\n")
        f.write(f"std  per-entry held-out log-pseudolikelihood = {summary['std_heldout_mean_log_pseudolikelihood_per_entry']:.12f}\n")
        f.write(f"mean E = {summary['mean_E']:.6f}\n")
        f.write(f"mean B = {summary['mean_B']:.6f}\n")
        f.write(f"mean Kx = {summary['mean_Kx']:.6f}\n")
        f.write(f"mean negative weights = {summary['mean_negative_weights']:.6f}\n")

    print("\n" + "=" * 100)
    print(f"[CV DONE] {summary['mode']}")
    print(f"mean total held-out ll = {summary['mean_heldout_total_log_pseudolikelihood']:.6f}")
    print(f"mean per-entry held-out ll = {summary['mean_heldout_mean_log_pseudolikelihood_per_entry']:.8f}")
    print(f"mean E = {summary['mean_E']:.2f}  mean B = {summary['mean_B']:.2f}  mean Kx = {summary['mean_Kx']:.2f}")
    print(f"mean negative weights = {summary['mean_negative_weights']:.2f}")
    print(f"[save] summary -> {out_dir / 'cv_summary.json'}")
    return summary


def main() -> None:
    args = parse_args()
    gt.openmp_set_num_threads(args.threads)
    gt.seed_rng(args.seed)
    np.random.seed(args.seed)

    out_dir = ensure_dir(args.out_dir)
    data = np.load(args.data, allow_pickle=True)
    X = np.asarray(data["X"], dtype=np.int8)
    N, M = X.shape
    vals = np.unique(X)
    if set(vals.tolist()) != {-1, 0, 1}:
        raise ValueError("Dataset values must be exactly {-1,0,1} for the zero-valued Ising model.")

    use_sbm = not args.no_sbm
    mode = "MDL+SBM" if use_sbm else "MDL-noSBM"

    print("=" * 100)
    print(f"[Fig.3 faithful] {mode} on Brazilian congress votes")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={X.shape}, unique={vals}")
    print(
        f"[params] seed={args.seed}, threads={args.threads}, folds={args.folds}, "
        f"max_outer_rounds={args.max_outer_rounds}, sweep_niter={args.sweep_niter}, "
        f"conv_abs_delta={args.conv_abs_delta}, stall_rounds={args.stall_rounds}, kappa={args.kappa}, "
        f"cv_restarts={args.cv_restarts}, full_restarts={args.full_restarts}",
        flush=True,
    )
    print(f"[out] {out_dir.resolve()}")

    top_summary: Dict[str, Any] = {
        "mode": mode,
        "data_path": args.data,
        "N": int(N),
        "M": int(M),
        "paper_fig3_anchor": {
            "full_fit_E": 1540 if use_sbm else None,
            "full_fit_positive_three_categories": True if use_sbm else None,
            "heldout_5fold": True,
        },
    }

    if not args.no_full_fit:
        full_dir = ensure_dir(out_dir / "full_fit")
        top_summary["full_fit"] = run_full_fit(X, args, full_dir, use_sbm=use_sbm)

    if not args.no_cv:
        cv_dir = ensure_dir(out_dir / "cv")
        top_summary["cv"] = run_cv(X, args, cv_dir, use_sbm=use_sbm)

    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(top_summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 100)
    print(f"[DONE] consolidated summary -> {out_dir / 'run_summary.json'}")


if __name__ == "__main__":
    main()
