#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, List

# ===================== PyCharm direct-run configuration =====================
DATA_PATH = "/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz"
OUT_DIR = "/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.6图3/out_fig3d_mdl_sbm_score_diagnostic"

FOLDS = 5
MAX_FOLDS_TO_RUN = 1   # None => full 5-fold
SEED = 1
THREADS = 1
MAX_OUTER_ROUNDS = 40
SWEEP_NITER = 10
CONV_ABS_DELTA = 1e-6
STALL_ROUNDS = 8
PROGRESS_EVERY = 1
VERBOSE = True
PRINT_PARAM_INTROSPECTION = False

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)
os.environ["MKL_NUM_THREADS"] = str(THREADS)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = str(THREADS)

import numpy as np
import graph_tool.all as gt


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    try:
        gt.seed_rng(seed)
    except Exception:
        pass


def make_folds(m: int, n_folds: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(m)
    rng.shuffle(idx)
    return [np.asarray(a, dtype=np.int64) for a in np.array_split(idx, n_folds)]


def subset_columns(x: np.ndarray, cols: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x[:, cols], dtype=np.int8)


def load_x_npz(path: Path) -> np.ndarray:
    obj = np.load(path, allow_pickle=True)
    if isinstance(obj, np.ndarray):
        X = obj
    elif "X" in obj:
        X = obj["X"]
    else:
        keys = list(obj.keys())
        if len(keys) == 1:
            X = obj[keys[0]]
        else:
            raise ValueError(f"Cannot infer matrix from npz keys: {keys}")
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be 2d, got shape {X.shape}")
    return np.ascontiguousarray(X)


def finite_stats(arr: np.ndarray) -> dict:
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    mask = np.isfinite(arr)
    out = {
        "size": int(arr.size),
        "finite": int(mask.sum()),
        "nonfinite": int((~mask).sum()),
        "min": None,
        "max": None,
        "mean": None,
        "std": None,
    }
    if mask.any():
        a = arr[mask]
        out.update(
            min=float(np.min(a)),
            max=float(np.max(a)),
            mean=float(np.mean(a)),
            std=float(np.std(a)),
        )
    return out


def format_stats(name: str, stats: dict) -> str:
    if stats["finite"] == 0:
        return f"{name}[finite={stats['finite']}/{stats['size']}, all_nonfinite]"
    return (
        f"{name}[finite={stats['finite']}/{stats['size']}, "
        f"min={stats['min']:.6g}, max={stats['max']:.6g}, "
        f"mean={stats['mean']:.6g}, std={stats['std']:.6g}]"
    )


def _theta_value_to_float(val: Any) -> float:
    if isinstance(val, (float, int, np.floating, np.integer)):
        return float(val)
    try:
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        if arr.size > 0:
            return float(arr[0])
    except Exception:
        pass
    try:
        seq = list(val)
        arr = np.asarray(seq, dtype=np.float64).reshape(-1)
        if arr.size > 0:
            return float(arr[0])
    except Exception as e:
        raise TypeError(f"Cannot convert theta value {val!r} of type {type(val)} to float") from e
    return float("nan")


def get_theta_vector(state) -> np.ndarray:
    g = state.get_graph()
    theta_prop = state.get_theta()
    vals = np.empty(int(g.num_vertices()), dtype=np.float64)
    for i, v in enumerate(g.vertices()):
        vals[i] = _theta_value_to_float(theta_prop[v])
    return vals


def get_edge_weight_vector(state) -> np.ndarray:
    g = state.get_graph()
    w_prop = state.get_x()
    vals = []
    for e in g.edges():
        vals.append(float(w_prop[e]))
    return np.asarray(vals, dtype=np.float64)


def build_dense_weight_matrix(state) -> np.ndarray:
    g = state.get_graph()
    n = int(g.num_vertices())
    w_prop = state.get_x()
    W = np.zeros((n, n), dtype=np.float64)
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = float(w_prop[e])
        W[u, v] = w
        W[v, u] = w
    return W


def get_num_blocks(state):
    try:
        bs = state.get_block_state()
        if hasattr(bs, "get_nonempty_B"):
            return int(bs.get_nonempty_B())
        if hasattr(bs, "levels") and len(bs.levels) > 0 and hasattr(bs.levels[0], "get_nonempty_B"):
            return int(bs.levels[0].get_nonempty_B())
    except Exception:
        pass
    return None


def get_tvals_array(state) -> np.ndarray:
    try:
        return np.asarray(state.get_tvals(), dtype=np.float64).reshape(-1)
    except Exception:
        return np.asarray([], dtype=np.float64)


def get_xvals_array(state) -> np.ndarray:
    try:
        return np.asarray(state.get_xvals(), dtype=np.float64).reshape(-1)
    except Exception:
        return np.asarray([], dtype=np.float64)


def summarize_state(state) -> dict:
    g = state.get_graph()
    theta = get_theta_vector(state)
    x = get_edge_weight_vector(state)
    tvals = get_tvals_array(state)
    xvals = get_xvals_array(state)
    try:
        S = float(state.entropy())
    except Exception:
        S = float("nan")
    return {
        "N": int(g.num_vertices()),
        "E": int(g.num_edges()),
        "B": get_num_blocks(state),
        "S": S,
        "K_theta": int(len(tvals)),
        "K_x": int(len(xvals)),
        "tvals": tvals,
        "xvals": xvals,
        "theta": finite_stats(theta),
        "x": finite_stats(x),
    }


def format_state_summary(prefix: str, s: dict) -> str:
    return (
        f"{prefix} E={s['E']}  B={s['B']}  S={s['S']:.6f}  K_theta={s['K_theta']}  K_x={s['K_x']}\n"
        f"    tvals={np.array2string(s['tvals'], precision=6, separator=', ')}\n"
        f"    xvals={np.array2string(s['xvals'], precision=6, separator=', ')}\n"
        f"    {format_stats('theta', s['theta'])}\n"
        f"    {format_stats('x', s['x'])}"
    )


def heldout_terms_zero_ising(X: np.ndarray, W: np.ndarray, theta: np.ndarray) -> np.ndarray:
    Xf = np.asarray(X, dtype=np.float64, order="F")
    H = W @ Xf
    H += theta[:, None]
    return Xf * H - np.log1p(2.0 * np.cosh(H))


def heldout_score_variants(X: np.ndarray, W: np.ndarray, theta: np.ndarray) -> dict:
    terms = heldout_terms_zero_ising(X, W, theta)
    mask_zero = (X == 0)
    mask_nz = ~mask_zero
    n = int(X.shape[0])
    m = int(X.shape[1])
    n_entries = int(X.size)
    nnz = int(mask_nz.sum())
    nzero = int(mask_zero.sum())

    total_all = float(np.sum(terms, dtype=np.float64))
    total_nz = float(np.sum(terms[mask_nz], dtype=np.float64)) if nnz else 0.0
    total_zero = float(np.sum(terms[mask_zero], dtype=np.float64)) if nzero else 0.0

    return {
        "n": n,
        "m": m,
        "entries_all": n_entries,
        "entries_nonzero": nnz,
        "entries_zero": nzero,
        "frac_nonzero": float(nnz / n_entries),
        "frac_zero": float(nzero / n_entries),
        "total_all_entries": total_all,
        "per_entry_all_entries": float(total_all / n_entries),
        "total_nonzero_only": total_nz,
        "per_nonzero_entry": float(total_nz / nnz) if nnz else None,
        "total_zero_only": total_zero,
        "per_zero_entry": float(total_zero / nzero) if nzero else None,
        "mean_per_session_all": float(total_all / m),
        "mean_per_session_nonzero": float(total_nz / m),
        "mean_per_node_all": float(total_all / n),
        "half_total_all_entries": float(0.5 * total_all),
        "half_total_nonzero_only": float(0.5 * total_nz),
    }


@dataclass
class FitResult:
    fold: int
    train_m: int
    test_m: int
    train_description_length: float
    num_edges: int
    num_blocks: int | None
    k_theta: int
    k_x: int
    elapsed_sec: float
    score_variants: dict


def fit_mdl_sbm_state(
    X_train: np.ndarray,
    seed: int,
    max_outer_rounds: int,
    sweep_niter: int,
    conv_abs_delta: float,
    stall_rounds: int,
    progress_every: int,
    verbose: bool,
):
    set_global_seed(seed)
    state = gt.PseudoIsingBlockState(X_train, has_zero=True)
    print("[fit] initial entropy args:", state.get_entropy_args())
    init_s = summarize_state(state)
    print(format_state_summary("[fit] initial state:", init_s))

    best_S = float("inf")
    best_state = state.copy()
    no_improve = 0
    t_start = time.time()

    for outer in range(max_outer_rounds):
        t_round = time.time()
        ret = state.mcmc_sweep(beta=np.inf, niter=sweep_niter)
        delta = float(ret[0])
        nmoves = int(ret[1]) if len(ret) > 1 else -1
        cur_S = float(state.entropy())
        elapsed = time.time() - t_round
        elapsed_all = time.time() - t_start

        if cur_S + 1e-12 < best_S:
            best_S = cur_S
            best_state = state.copy()
            no_improve = 0
            best_flag = "  [best]"
        else:
            no_improve += 1
            best_flag = ""

        if verbose or (outer % max(1, progress_every) == 0):
            s = summarize_state(state)
            progress = 100.0 * (outer + 1) / max_outer_rounds
            print(
                f"    round={outer:03d}/{max_outer_rounds - 1:03d}  progress={progress:6.2f}%  "
                f"dS={delta: .6g}  nmoves={nmoves}  S={s['S']: .6f}  "
                f"E={s['E']}  B={s['B']}  K_theta={s['K_theta']}  K_x={s['K_x']}  "
                f"dt={elapsed:.2f}s  wall={elapsed_all:.2f}s{best_flag}"
            )
            print(f"      tvals={np.array2string(s['tvals'], precision=6, separator=', ')}")
            print(f"      xvals={np.array2string(s['xvals'], precision=6, separator=', ')}")
            print(f"      {format_stats('theta', s['theta'])}")
            print(f"      {format_stats('x', s['x'])}")

        if abs(delta) <= conv_abs_delta:
            print(f"    [stop] convergence reached: |dS|={abs(delta):.3e} <= {conv_abs_delta:.3e}")
            break
        if no_improve >= stall_rounds:
            print(f"    [stop] no improvement for {stall_rounds} outer rounds")
            break

    best_s = summarize_state(best_state)
    print(format_state_summary("[fit] best state:", best_s))
    return best_state


def evaluate_one_fold(
    X: np.ndarray,
    fold_id: int,
    test_cols: np.ndarray,
    all_cols: np.ndarray,
    seed: int,
    max_outer_rounds: int,
    sweep_niter: int,
    conv_abs_delta: float,
    stall_rounds: int,
    progress_every: int,
    verbose: bool,
) -> FitResult:
    train_cols = np.setdiff1d(all_cols, test_cols, assume_unique=True)
    X_train = subset_columns(X, train_cols)
    X_test = subset_columns(X, test_cols)

    print("-" * 120)
    print(f"[cv] fold={fold_id}/{FOLDS}  seed={seed}  trainM={X_train.shape[1]}  testM={X_test.shape[1]}")

    t0 = time.time()
    state = fit_mdl_sbm_state(
        X_train=X_train,
        seed=seed,
        max_outer_rounds=max_outer_rounds,
        sweep_niter=sweep_niter,
        conv_abs_delta=conv_abs_delta,
        stall_rounds=stall_rounds,
        progress_every=progress_every,
        verbose=verbose,
    )

    W = build_dense_weight_matrix(state)
    theta = get_theta_vector(state)
    scores = heldout_score_variants(X_test, W, theta)
    elapsed = time.time() - t0

    s = summarize_state(state)
    print(
        f"[cv] fold={fold_id} done: total_all={scores['total_all_entries']:.6f}  "
        f"per_entry_all={scores['per_entry_all_entries']:.6f}  "
        f"total_nonzero={scores['total_nonzero_only']:.6f}  "
        f"per_nonzero={scores['per_nonzero_entry']:.6f}  elapsed={elapsed:.2f}s"
    )
    print(
        f"[score breakdown] zero_frac={scores['frac_zero']:.6f}  nonzero_frac={scores['frac_nonzero']:.6f}  "
        f"zero_total={scores['total_zero_only']:.6f}  half_total={scores['half_total_all_entries']:.6f}"
    )

    return FitResult(
        fold=fold_id,
        train_m=int(X_train.shape[1]),
        test_m=int(X_test.shape[1]),
        train_description_length=float(state.entropy()),
        num_edges=s["E"],
        num_blocks=s["B"],
        k_theta=s["K_theta"],
        k_x=s["K_x"],
        elapsed_sec=float(elapsed),
        score_variants=scores,
    )


def main():
    if FOLDS < 2:
        raise ValueError("FOLDS must be >= 2")

    data_path = Path(DATA_PATH).expanduser().resolve()
    out_dir = Path(OUT_DIR).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    X = load_x_npz(data_path).astype(np.int8, copy=False)
    uniq = np.unique(X)
    if not np.all(np.isin(uniq, [-1, 0, 1])):
        raise ValueError(f"Expected entries in {{-1,0,1}}, got {uniq}")

    n, m = X.shape
    all_cols = np.arange(m, dtype=np.int64)
    folds = make_folds(m, FOLDS, SEED)

    print("=" * 120)
    print("[Fig.3d MDL+SBM] score-diagnostic run")
    print(f"[data] path={data_path}")
    print(f"[data] X.shape={X.shape}, unique={uniq}")
    vals, counts = np.unique(X, return_counts=True)
    print(f"[data] counts={dict(zip(vals.tolist(), counts.tolist()))}")
    print(f"[params] folds={FOLDS}, max_folds_to_run={MAX_FOLDS_TO_RUN}, seed={SEED}, threads={THREADS}")
    print(
        f"[params] max_outer_rounds={MAX_OUTER_ROUNDS}, sweep_niter={SWEEP_NITER}, "
        f"conv_abs_delta={CONV_ABS_DELTA}, stall_rounds={STALL_ROUNDS}, progress_every={PROGRESS_EVERY}"
    )
    print(f"[out] {out_dir}")
    print("=" * 120)

    results = []
    iterable = list(enumerate(folds, start=1))
    if MAX_FOLDS_TO_RUN is not None:
        iterable = iterable[:int(MAX_FOLDS_TO_RUN)]

    for i, test_cols in iterable:
        fold_seed = SEED * 1000 + i
        res = evaluate_one_fold(
            X=X,
            fold_id=i,
            test_cols=test_cols,
            all_cols=all_cols,
            seed=fold_seed,
            max_outer_rounds=MAX_OUTER_ROUNDS,
            sweep_niter=SWEEP_NITER,
            conv_abs_delta=CONV_ABS_DELTA,
            stall_rounds=STALL_ROUNDS,
            progress_every=PROGRESS_EVERY,
            verbose=VERBOSE,
        )
        results.append(res)

    summary = {
        "data_path": str(data_path),
        "out_dir": str(out_dir),
        "N": int(n),
        "M": int(m),
        "fold_results": [asdict(r) for r in results],
    }

    if results:
        keys = list(results[0].score_variants.keys())
        agg = {}
        for k in keys:
            vals = [r.score_variants[k] for r in results if isinstance(r.score_variants[k], (float, int)) and r.score_variants[k] is not None]
            if vals:
                agg[f"mean_{k}"] = float(np.mean(vals))
                agg[f"std_{k}"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary.update(agg)

    with open(out_dir / "score_diagnostic_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 120)
    print("[done]")
    if results:
        fr = results[0].score_variants
        print(f"[first fold] total_all_entries   = {fr['total_all_entries']:.6f}")
        print(f"[first fold] total_nonzero_only  = {fr['total_nonzero_only']:.6f}")
        print(f"[first fold] half_total_all      = {fr['half_total_all_entries']:.6f}")
        print(f"[first fold] zero_only_total     = {fr['total_zero_only']:.6f}")
        print(f"[first fold] per_entry_all       = {fr['per_entry_all_entries']:.6f}")
        print(f"[first fold] per_nonzero_entry   = {fr['per_nonzero_entry']:.6f}")
        print(f"[first fold] mean_per_session    = {fr['mean_per_session_all']:.6f}")
        print(f"[first fold] mean_per_node       = {fr['mean_per_node_all']:.6f}")
    print(f"[saved] {out_dir / 'score_diagnostic_results.json'}")
    print("=" * 120)


if __name__ == "__main__":
    main()
