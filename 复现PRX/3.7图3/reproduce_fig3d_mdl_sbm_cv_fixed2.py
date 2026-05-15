#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Robust reproduction of PRX 2025 Fig. 3(d) MDL+SBM held-out score
for the Brazilian congress votes dataset, targeting graph-tool 2.98.

Design principle:
- keep only the minimum machinery needed for Fig.3(d);
- avoid graph-tool API calls that are not needed for the held-out score;
- compute the held-out pseudolikelihood manually from inferred W, theta.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse

try:
    import graph_tool.all as gt
except Exception as e:
    raise RuntimeError("Please run this script inside your graph-tool 2.98 environment.") from e


# =========================
# user parameters
# =========================
DATA_PATH = "/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz"
OUT_DIR = "out_fig3d_mdl_sbm_cv_optimized"

N_FOLDS = 5
SEED = 1
THREADS = 1

MAX_OUTER_ROUNDS = 50
SWEEP_NITER = 8
CONV_ABS_DELTA = 1e-3
STALL_ROUNDS = 2
KAPPA = 1.0
PROGRESS_EVERY = 1
SAVE_FOLD_MODELS = True


# =========================
# utilities
# =========================
def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def stable_log_1_plus_2cosh(h: np.ndarray) -> np.ndarray:
    a = np.abs(h)
    # log(1 + exp(a) + exp(-a)) = a + log(exp(-a) + 1 + exp(-2a))
    return a + np.log1p(np.exp(-a) + np.exp(-2.0 * a))


def heldout_log_pseudolikelihood_zero_ising(
    X_test: np.ndarray,
    W_csr: sparse.csr_matrix,
    theta: np.ndarray,
) -> tuple[float, float]:
    Xf = np.asarray(X_test, dtype=np.float64)
    h = W_csr @ Xf
    h += theta[:, None]
    ll_mat = Xf * h - stable_log_1_plus_2cosh(h)
    total_ll = float(ll_mat.sum())
    mean_ll = float(total_ll / Xf.size)
    return total_ll, mean_ll


def make_5fold_column_splits(M: int, n_folds: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(M)
    rng.shuffle(idx)
    return list(np.array_split(idx, n_folds))


def prop_to_numpy(pm, n: int | None = None, default_scalar: float = 0.0) -> np.ndarray:
    """Safely convert graph-tool property map / scalar / None to numpy array."""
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
            return np.asarray([scalar], dtype=np.float64)
        return np.full(n, float(scalar), dtype=np.float64)

    if arr.dtype == object and arr.size == 1 and arr.reshape(-1)[0] is None:
        if n is None:
            return np.asarray([default_scalar], dtype=np.float64)
        return np.full(n, default_scalar, dtype=np.float64)

    if n is not None and arr.shape[0] != n:
        if arr.size == 1:
            scalar = arr.reshape(-1)[0]
            if scalar is None:
                scalar = default_scalar
            return np.full(n, float(scalar), dtype=np.float64)
        raise ValueError(f"property map length mismatch: got {arr.shape[0]}, expected {n}")

    return arr


def get_num_blocks_from_state(state) -> int:
    bs = state.get_block_state()
    try:
        if hasattr(bs, "levels") and len(bs.levels) > 0:
            base = bs.levels[0]
            b = prop_to_numpy(base.get_blocks(), n=state.get_graph().num_vertices())
            return int(np.unique(b).size)
    except Exception:
        pass
    try:
        b = prop_to_numpy(bs.get_blocks(), n=state.get_graph().num_vertices())
        return int(np.unique(b).size)
    except Exception:
        return -1


def extract_theta_safe(state, n: int) -> tuple[np.ndarray, str]:
    """
    Extract per-node theta robustly.
    In graph-tool 2.98 this may be:
    - a property map,
    - a scalar / 0-d array,
    - None (often meaning a degenerate zero/constant case).
    """
    try:
        theta_pm = state.get_theta()
        theta = np.asarray(prop_to_numpy(theta_pm, n=n, default_scalar=0.0), dtype=np.float64).reshape(n)
        if np.all(np.isfinite(theta)):
            return theta, "get_theta"
    except Exception:
        pass

    # Conservative fallback: if graph-tool does not materialize theta,
    # use zero field. This is especially plausible when Kt == 1.
    return np.zeros(n, dtype=np.float64), "zeros_fallback"



def state_to_sparse_W_and_theta(state, n: int) -> tuple[sparse.csr_matrix, np.ndarray, str]:
    g = state.get_graph()
    w = state.get_x()

    rows = []
    cols = []
    vals = []
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        x = float(w[e])
        rows.extend((u, v))
        cols.extend((v, u))
        vals.extend((x, x))

    W = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    theta, theta_source = extract_theta_safe(state, n)
    return W, theta, theta_source



def fit_mdl_sbm_on_train(X_train: np.ndarray, fold_seed: int):
    np.random.seed(fold_seed)

    state = gt.PseudoIsingBlockState(
        X_train,
        has_zero=True,
        directed=False,
        self_loops=False,
        nested=True,
        latent_edges=True,
        sbm=True,
        xdist=True,
        tdist=[True],
    )

    # Official docs: update_entropy_args() persists the default entropy args.
    # We keep these because the mcmc sweeps depend on them, but later avoid
    # get_S(), which is one of the fragile calls in 2.98 for this state.
    state.update_entropy_args(
        latent_edges=True,
        sbm=True,
        xdist=True,
        tdist=[True],
        active=True,
    )

    history = []
    stall = 0
    prev_S = float(state.entropy())

    for outer in range(1, MAX_OUTER_ROUNDS + 1):
        dS, nmoves = state.mcmc_sweep(
            beta=np.inf,
            niter=SWEEP_NITER,
            k=KAPPA,
            edge=1.0,
            edge_swap=1.0,
            edge_multiflip=1.0,
            theta=1.0,
            theta_multiflip=1.0,
            sbm=1.0,
            xvals=1.0,
            tvals=1.0,
            verbose=False,
        )

        cur_S = float(state.entropy())
        E = int(state.get_graph().num_edges())
        B = get_num_blocks_from_state(state)

        try:
            Kx = int(len(np.asarray(state.get_xvals(), dtype=np.float64)))
        except Exception:
            Kx = -1
        try:
            Kt = int(len(np.asarray(state.get_tvals(), dtype=np.float64)))
        except Exception:
            try:
                Kt = int(len(np.asarray(state.get_tvals(0), dtype=np.float64)))
            except Exception:
                Kt = -1

        rec = {
            "outer": outer,
            "dS": float(dS),
            "S": cur_S,
            "nmoves": int(nmoves),
            "E": E,
            "B": B,
            "Kx": Kx,
            "Kt": Kt,
        }
        history.append(rec)

        if outer % PROGRESS_EVERY == 0:
            print(
                f"    round {outer:02d}: dS={float(dS): .6g}  "
                f"S={cur_S: .6g}  E={E}  B={B}  Kx={Kx}  Kt={Kt}  nmoves={int(nmoves)}"
            )

        if abs(float(dS)) < CONV_ABS_DELTA or abs(prev_S - cur_S) < CONV_ABS_DELTA:
            stall += 1
        else:
            stall = 0
        prev_S = cur_S

        if stall >= STALL_ROUNDS:
            print(f"    [stop] stall reached: {stall} consecutive near-converged rounds")
            break

    return state, history


# =========================
# main
# =========================
def main():
    gt.openmp_set_num_threads(THREADS)

    out_dir = ensure_dir(OUT_DIR)
    print("=" * 100)
    print("[Fig.3d MDL+SBM] fivefold held-out log-likelihood on Brazilian congress votes")
    print(f"[data] path={DATA_PATH}")
    print(f"[out ] dir ={out_dir.resolve()}")

    data = np.load(DATA_PATH, allow_pickle=True)
    X = np.asarray(data["X"], dtype=np.int8)
    N, M = X.shape
    vals = np.unique(X)
    print(f"[data] X.shape={X.shape}, unique={vals}")
    if set(vals.tolist()) != {-1, 0, 1}:
        raise ValueError("Dataset values must be exactly {-1,0,1} for the zero-valued Ising model.")

    print(
        f"[params] folds={N_FOLDS}, seed={SEED}, threads={THREADS}, "
        f"max_outer_rounds={MAX_OUTER_ROUNDS}, sweep_niter={SWEEP_NITER}, "
        f"conv_abs_delta={CONV_ABS_DELTA}, stall_rounds={STALL_ROUNDS}, kappa={KAPPA}"
    )

    fold_test_cols = make_5fold_column_splits(M, N_FOLDS, SEED)
    split_path = out_dir / f"splits_5fold_seed{SEED}.npz"
    np.savez(split_path, **{f"fold_{i+1}": fold_test_cols[i] for i in range(N_FOLDS)})
    print(f"[save] splits -> {split_path}")

    fold_results = []

    for fold_id, test_cols in enumerate(fold_test_cols, start=1):
        train_mask = np.ones(M, dtype=bool)
        train_mask[test_cols] = False
        train_cols = np.where(train_mask)[0]

        X_train = X[:, train_cols]
        X_test = X[:, test_cols]

        print("\n" + "-" * 100)
        print(
            f"[fold {fold_id}/{N_FOLDS}] trainM={X_train.shape[1]}  testM={X_test.shape[1]}  "
            f"test_cols[:10]={test_cols[:10].tolist()}"
        )

        t0 = time.time()
        state, hist = fit_mdl_sbm_on_train(X_train, fold_seed=SEED * 1000 + fold_id)
        fit_sec = time.time() - t0

        W_csr, theta, theta_source = state_to_sparse_W_and_theta(state, n=N)
        total_ll, mean_ll = heldout_log_pseudolikelihood_zero_ising(X_test, W_csr, theta)

        E = int(state.get_graph().num_edges())
        B = get_num_blocks_from_state(state)
        last_S = float(hist[-1]["S"]) if hist else float("nan")

        result = {
            "fold": fold_id,
            "train_M": int(X_train.shape[1]),
            "test_M": int(X_test.shape[1]),
            "E": E,
            "B": B,
            "theta_source": theta_source,
            "final_joint_description_length": last_S,
            "heldout_total_log_pseudolikelihood": total_ll,
            "heldout_mean_log_pseudolikelihood_per_entry": mean_ll,
            "fit_seconds": fit_sec,
            "history": hist,
        }
        fold_results.append(result)

        print(
            f"[fold {fold_id}] E={E}, B={B}, theta={theta_source}, final_S={last_S:.6f}, "
            f"heldout_total_ll={total_ll:.6f}, heldout_mean_per_entry={mean_ll:.8f}, fit_time={fit_sec:.1f}s"
        )

        if SAVE_FOLD_MODELS:
            model_path = out_dir / f"fold_{fold_id}_model.npz"
            coo = W_csr.tocoo()
            np.savez(
                model_path,
                rows=coo.row.astype(np.int32),
                cols=coo.col.astype(np.int32),
                vals=coo.data.astype(np.float64),
                shape=np.array(W_csr.shape, dtype=np.int32),
                theta=theta.astype(np.float64),
            )
            print(f"[save] fold model -> {model_path}")

    total_scores = np.array([r["heldout_total_log_pseudolikelihood"] for r in fold_results], dtype=float)
    mean_entry_scores = np.array([r["heldout_mean_log_pseudolikelihood_per_entry"] for r in fold_results], dtype=float)
    Es = np.array([r["E"] for r in fold_results], dtype=int)
    Bs = np.array([r["B"] for r in fold_results], dtype=int)

    summary = {
        "data_path": DATA_PATH,
        "N": int(N),
        "M": int(M),
        "seed": SEED,
        "n_folds": N_FOLDS,
        "mean_heldout_total_log_pseudolikelihood": float(total_scores.mean()),
        "std_heldout_total_log_pseudolikelihood": float(total_scores.std(ddof=1)),
        "mean_heldout_mean_log_pseudolikelihood_per_entry": float(mean_entry_scores.mean()),
        "std_heldout_mean_log_pseudolikelihood_per_entry": float(mean_entry_scores.std(ddof=1)),
        "mean_E": float(Es.mean()),
        "std_E": float(Es.std(ddof=1)) if len(Es) > 1 else 0.0,
        "mean_B": float(Bs.mean()),
        "std_B": float(Bs.std(ddof=1)) if len(Bs) > 1 else 0.0,
        "fold_results": fold_results,
    }

    summary_path = out_dir / "summary_fig3d_mdl_sbm_cv_optimized.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 100)
    print("[FINAL] MDL + SBM fivefold held-out log-likelihood")
    print(f"mean total held-out log-pseudolikelihood = {summary['mean_heldout_total_log_pseudolikelihood']:.6f}")
    print(f"std  total held-out log-pseudolikelihood = {summary['std_heldout_total_log_pseudolikelihood']:.6f}")
    print(f"mean per-entry held-out log-pseudolikelihood = {summary['mean_heldout_mean_log_pseudolikelihood_per_entry']:.8f}")
    print(f"std  per-entry held-out log-pseudolikelihood = {summary['std_heldout_mean_log_pseudolikelihood_per_entry']:.8f}")
    print(f"mean inferred E = {summary['mean_E']:.2f}")
    print(f"mean inferred B = {summary['mean_B']:.2f}")
    print(f"[save] summary -> {summary_path}")


if __name__ == "__main__":
    main()
