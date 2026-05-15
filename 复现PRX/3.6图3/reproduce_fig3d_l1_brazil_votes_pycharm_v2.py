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
OUT_DIR = "/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.6图3/out_fig3d_l1_cv_pycharm_v2"

# 用和 MDL+SBM 一样的 5-fold 切分；只想先跑一折时，把 MAX_FOLDS_TO_RUN 设为 1
FOLDS = 5
MAX_FOLDS_TO_RUN = 3
SEED = 1
THREADS = 1

# L1 拟合参数
LAMBDA_L1 = 14.2877   # 你之前 L1-CV 曲线附近的最优量级
# MAX_OUTER_ROUNDS = 18
MAX_OUTER_ROUNDS = 50
SWEEP_NITER = 8
CONV_ABS_DELTA = 1e-3
STALL_ROUNDS = 2
PROGRESS_EVERY = 1
VERBOSE = True

PRINT_PARAM_INTROSPECTION = True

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


def safe_prop_debug(prop: Any) -> str:
    info = [f"type={type(prop)}"]
    for name in ["value_type", "key_type", "a", "fa"]:
        try:
            obj = getattr(prop, name)
            if callable(obj) and name in ("value_type", "key_type"):
                obj = obj()
            if name in ("a", "fa"):
                arr = np.asarray(obj)
                info.append(f"has_{name}=True")
                info.append(f"{name}_ndim={arr.ndim}")
                info.append(f"{name}_shape={arr.shape}")
            else:
                info.append(f"{name}={obj}")
        except Exception:
            info.append(f"has_{name}=False")
    return ", ".join(info)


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


def stable_log1p_2cosh(h: np.ndarray) -> np.ndarray:
    ah = np.abs(h)
    return ah + np.log1p(np.exp(-ah) + np.exp(-2.0 * ah))


def zero_ising_logp_entries(X: np.ndarray, W: np.ndarray, theta: np.ndarray) -> np.ndarray:
    Xf = np.asarray(X, dtype=np.float64, order="F")
    H = W @ Xf
    H += theta[:, None]
    H = np.nan_to_num(H, nan=0.0, posinf=1e6, neginf=-1e6)
    logZ = stable_log1p_2cosh(H)
    return np.where(Xf == 0, -logZ, np.where(Xf > 0, H - logZ, -H - logZ))


def compute_four_scores(X: np.ndarray, W: np.ndarray, theta: np.ndarray) -> dict:
    logp = zero_ising_logp_entries(X, W, theta)
    total_all = float(np.sum(logp))
    per_entry_all = float(total_all / logp.size)
    mask_nz = (X != 0)
    nz_count = int(np.count_nonzero(mask_nz))
    if nz_count > 0:
        total_nz = float(np.sum(logp[mask_nz]))
        per_nz = float(total_nz / nz_count)
    else:
        total_nz = float("nan")
        per_nz = float("nan")
    return {
        "total_all_entries": total_all,
        "per_entry_all_entries": per_entry_all,
        "total_nonzero_only": total_nz,
        "per_nonzero_entry": per_nz,
        "num_all_entries": int(logp.size),
        "num_nonzero_entries": nz_count,
    }


def default_theta_init_from_data(X: np.ndarray) -> np.ndarray:
    xp = np.count_nonzero(X > 0, axis=1).astype(float)
    xm = np.count_nonzero(X < 0, axis=1).astype(float)
    eps = 0.5
    return 0.5 * np.log((xp + eps) / (xm + eps))


def trinary_mean_var_from_field(H: np.ndarray):
    H = np.nan_to_num(H, nan=0.0, posinf=1e6, neginf=-1e6)
    m = np.maximum(0.0, np.abs(H))
    e0 = np.exp(-m)
    ep = np.exp(H - m)
    em = np.exp(-H - m)
    Z = e0 + ep + em
    pp = ep / Z
    pm = em / Z
    mean = pp - pm
    ex2 = pp + pm
    var = np.maximum(ex2 - mean * mean, 1e-12)
    return mean, var


def estimate_theta_from_W_and_data(X: np.ndarray, W: np.ndarray, theta_init=None,
                                   max_iter: int = 40, tol: float = 1e-8, verbose: bool = False) -> np.ndarray:
    Xf = np.asarray(X, dtype=float)
    H0 = np.nan_to_num(W @ Xf, nan=0.0, posinf=1e6, neginf=-1e6)
    if theta_init is None:
        theta = default_theta_init_from_data(Xf)
    else:
        theta = np.asarray(theta_init, dtype=float).reshape(-1).copy()
        if theta.size != X.shape[0]:
            theta = default_theta_init_from_data(Xf)
        else:
            bad = ~np.isfinite(theta)
            if np.any(bad):
                fallback = default_theta_init_from_data(Xf)
                theta[bad] = fallback[bad]
    for it in range(1, max_iter + 1):
        H = H0 + theta[:, None]
        mean, var = trinary_mean_var_from_field(H)
        g = np.sum(Xf - mean, axis=1)
        h = -np.sum(var, axis=1) - 1e-12
        step = np.clip(g / h, -5.0, 5.0)
        theta_new = theta - step
        theta_new = np.nan_to_num(theta_new, nan=0.0, posinf=1e6, neginf=-1e6)
        delta = float(np.max(np.abs(theta_new - theta)))
        theta = theta_new
        if verbose and (it <= 3 or it % 10 == 0 or delta < tol):
            print(f"[theta-refit] iter={it:02d} max|Δθ|={delta:.3e}")
        if delta < tol:
            break
    return theta


def resolve_theta_for_state(state, X_train: np.ndarray, W: np.ndarray, verbose: bool = False) -> np.ndarray:
    N = X_train.shape[0]
    raw = None
    ok = False
    try:
        raw = get_theta_vector(state)
        ok = np.isfinite(raw).all()
    except Exception:
        ok = False
    if ok:
        return raw
    if verbose:
        print("[warn] state.get_theta() 不可直接使用，改为基于 W 和训练数据重新估计 theta。")
    return estimate_theta_from_W_and_data(X_train, W, theta_init=raw, verbose=verbose)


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


def summarize_state(state, X_train_for_theta: np.ndarray | None = None) -> dict:
    g = state.get_graph()
    x = get_edge_weight_vector(state)
    W = build_dense_weight_matrix(state)
    try:
        theta_direct = get_theta_vector(state)
    except Exception:
        theta_direct = np.asarray([], dtype=np.float64)
    theta = theta_direct
    if (theta.size == 0 or not np.isfinite(theta).all()) and X_train_for_theta is not None:
        theta = resolve_theta_for_state(state, X_train_for_theta, W, verbose=False)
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


def print_param_introspection(state) -> None:
    print("[debug] get_theta():", safe_prop_debug(state.get_theta()))
    print("[debug] get_x():", safe_prop_debug(state.get_x()))
    try:
        tvals = get_tvals_array(state)
        print(f"[debug] get_tvals(): shape={tvals.shape}, vals={tvals}")
    except Exception as e:
        print(f"[debug] get_tvals() unavailable: {type(e).__name__}: {e}")
    try:
        xvals = get_xvals_array(state)
        print(f"[debug] get_xvals(): shape={xvals.shape}, vals={xvals}")
    except Exception as e:
        print(f"[debug] get_xvals() unavailable: {type(e).__name__}: {e}")


def format_state_summary(prefix: str, s: dict) -> str:
    return (
        f"{prefix} E={s['E']}  B={s['B']}  S={s['S']:.6f}  K_theta={s['K_theta']}  K_x={s['K_x']}\n"
        f"    tvals={np.array2string(s['tvals'], precision=6, separator=', ')}\n"
        f"    xvals={np.array2string(s['xvals'], precision=6, separator=', ')}\n"
        f"    {format_stats('theta', s['theta'])}\n"
        f"    {format_stats('x', s['x'])}"
    )


@dataclass
class FitResult:
    fold: int
    train_m: int
    test_m: int
    lambda_l1: float
    train_description_length: float
    heldout_total_all_entries: float
    heldout_per_entry_all_entries: float
    heldout_total_nonzero_only: float
    heldout_per_nonzero_entry: float
    num_edges: int
    num_blocks: int | None
    k_theta: int
    k_x: int
    elapsed_sec: float


def fit_l1_state(
    X_train: np.ndarray,
    seed: int,
    lam: float,
    max_outer_rounds: int,
    sweep_niter: int,
    conv_abs_delta: float,
    stall_rounds: int,
    progress_every: int,
    verbose: bool,
):
    set_global_seed(seed)
    state = gt.PseudoIsingBlockState(
        X_train,
        has_zero=True,
        disable_xdist=True,
        disable_tdist=True,
        directed=False,
        self_loops=False,
    )
    state.update_entropy_args(xl1=float(lam), sbm=False)
    entropy_args = state.get_entropy_args()
    print("[fit] initial entropy args:", entropy_args)

    if PRINT_PARAM_INTROSPECTION:
        print_param_introspection(state)

    init_s = summarize_state(state, X_train_for_theta=X_train)
    print(format_state_summary("[fit] initial state:", init_s))

    best_S = float("inf")
    best_state = state.copy()
    no_improve = 0
    t_start = time.time()

    for outer in range(max_outer_rounds):
        t_round = time.time()
        ret = state.mcmc_sweep(
            beta=np.inf,
            niter=sweep_niter,
            sbm=0,
            edge_multiflip=0,
            theta_multiflip=0,
            xvals=0,
            tvals=0,
            verbose=False,
        )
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
            s = summarize_state(state, X_train_for_theta=X_train)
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

    best_s = summarize_state(best_state, X_train_for_theta=X_train)
    print(format_state_summary("[fit] best state:", best_s))
    return best_state


def evaluate_one_fold(
    X: np.ndarray,
    fold_id: int,
    test_cols: np.ndarray,
    all_cols: np.ndarray,
    seed: int,
    lam: float,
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
    print(f"[cv] fold={fold_id}/{FOLDS}  seed={seed}  trainM={X_train.shape[1]}  testM={X_test.shape[1]}  lambda={lam:.6g}")

    t0 = time.time()
    state = fit_l1_state(
        X_train=X_train,
        seed=seed,
        lam=lam,
        max_outer_rounds=max_outer_rounds,
        sweep_niter=sweep_niter,
        conv_abs_delta=conv_abs_delta,
        stall_rounds=stall_rounds,
        progress_every=progress_every,
        verbose=verbose,
    )

    W = build_dense_weight_matrix(state)
    theta = resolve_theta_for_state(state, X_train, W, verbose=verbose)
    scores = compute_four_scores(X_test, W, theta)
    elapsed = time.time() - t0

    s = summarize_state(state, X_train_for_theta=X_train)
    print(
        f"[cv] fold={fold_id} done: total_all={scores['total_all_entries']:.6f}  "
        f"per_entry={scores['per_entry_all_entries']:.6f}  "
        f"total_nz={scores['total_nonzero_only']:.6f}  "
        f"per_nz={scores['per_nonzero_entry']:.6f}  elapsed={elapsed:.2f}s"
    )

    return FitResult(
        fold=fold_id,
        train_m=int(X_train.shape[1]),
        test_m=int(X_test.shape[1]),
        lambda_l1=float(lam),
        train_description_length=float(state.entropy()),
        heldout_total_all_entries=float(scores['total_all_entries']),
        heldout_per_entry_all_entries=float(scores['per_entry_all_entries']),
        heldout_total_nonzero_only=float(scores['total_nonzero_only']),
        heldout_per_nonzero_entry=float(scores['per_nonzero_entry']),
        num_edges=s['E'],
        num_blocks=s['B'],
        k_theta=s['K_theta'],
        k_x=s['K_x'],
        elapsed_sec=float(elapsed),
    )


def main():
    if FOLDS < 2:
        raise ValueError("FOLDS must be >= 2. 想先只跑一折，请保留 FOLDS=5，并把 MAX_FOLDS_TO_RUN=1。")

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
    print("[Fig.3d L1] held-out pseudo-log-likelihood with four score conventions")
    print(f"[data] path={data_path}")
    print(f"[data] X.shape={X.shape}, unique={uniq}")
    print(f"[params] folds={FOLDS}, max_folds_to_run={MAX_FOLDS_TO_RUN}, seed={SEED}, threads={THREADS}")
    print(
        f"[params] lambda_l1={LAMBDA_L1}, max_outer_rounds={MAX_OUTER_ROUNDS}, sweep_niter={SWEEP_NITER}, "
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
            lam=LAMBDA_L1,
            max_outer_rounds=MAX_OUTER_ROUNDS,
            sweep_niter=SWEEP_NITER,
            conv_abs_delta=CONV_ABS_DELTA,
            stall_rounds=STALL_ROUNDS,
            progress_every=PROGRESS_EVERY,
            verbose=VERBOSE,
        )
        results.append(res)

    total_all = np.array([r.heldout_total_all_entries for r in results], dtype=np.float64)
    per_entry = np.array([r.heldout_per_entry_all_entries for r in results], dtype=np.float64)
    total_nz = np.array([r.heldout_total_nonzero_only for r in results], dtype=np.float64)
    per_nz = np.array([r.heldout_per_nonzero_entry for r in results], dtype=np.float64)

    summary = {
        "data_path": str(data_path),
        "out_dir": str(out_dir),
        "N": int(n),
        "M": int(m),
        "lambda_l1": float(LAMBDA_L1),
        "mean_total_all_entries": float(np.mean(total_all)),
        "std_total_all_entries": float(np.std(total_all, ddof=1)) if len(total_all) > 1 else 0.0,
        "mean_per_entry_all_entries": float(np.mean(per_entry)),
        "std_per_entry_all_entries": float(np.std(per_entry, ddof=1)) if len(per_entry) > 1 else 0.0,
        "mean_total_nonzero_only": float(np.mean(total_nz)),
        "std_total_nonzero_only": float(np.std(total_nz, ddof=1)) if len(total_nz) > 1 else 0.0,
        "mean_per_nonzero_entry": float(np.mean(per_nz)),
        "std_per_nonzero_entry": float(np.std(per_nz, ddof=1)) if len(per_nz) > 1 else 0.0,
        "fold_results": [asdict(r) for r in results],
    }

    with open(out_dir / "cv_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    np.savez_compressed(
        out_dir / "cv_results_arrays.npz",
        total_all_entries=total_all,
        per_entry_all_entries=per_entry,
        total_nonzero_only=total_nz,
        per_nonzero_entry=per_nz,
    )

    print("=" * 120)
    print("[done]")
    print(f"[total_all] per-fold = {total_all}")
    print(f"[total_all] mean     = {summary['mean_total_all_entries']:.6f}")
    print(f"[per_entry] per-fold = {per_entry}")
    print(f"[per_entry] mean     = {summary['mean_per_entry_all_entries']:.6f}")
    print(f"[total_nz] per-fold  = {total_nz}")
    print(f"[total_nz] mean      = {summary['mean_total_nonzero_only']:.6f}")
    print(f"[per_nz] per-fold    = {per_nz}")
    print(f"[per_nz] mean        = {summary['mean_per_nonzero_entry']:.6f}")
    print(f"[saved] {out_dir / 'cv_results.json'}")
    print(f"[saved] {out_dir / 'cv_results_arrays.npz'}")
    print("=" * 120)


if __name__ == "__main__":
    main()
