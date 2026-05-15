#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pure-L1 style fivefold CV for PRX 2025 Fig.3(b), graph-tool 2.98 compatible.

Important implementation note:
- We disable SBM in the inference objective.
- We KEEP latent_edges=True, otherwise edge_mcmc_sweep becomes effectively inactive
  in this graph-tool setup and the graph stays empty.
- Thus this is the closest practical "pure L1" implementation within
  PseudoIsingBlockState on graph-tool 2.98, without an SBM prior during inference.
- Post-hoc SBM is fitted ONLY for node colors in panel (b), matching the paper logic.

Outputs to OUTROOT/l1_pure_fixed/:
  - l1_cv_all_folds.csv
  - l1_cv_curve.csv
  - l1_theta_diagnostics.csv
  - l1_full_round_logs.csv
  - l1_summary.json
  - l1_full_edges.csv
  - l1_weights.npy
  - l1_node_blocks.csv
  - l1_positions.npy
"""

import os
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path

import numpy as np
import pandas as pd
import graph_tool.all as gt


# =============================================================================
# Paths (edit if needed)
# =============================================================================

NPZ_PATH = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz"

OUTROOT = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.3复现图3/3.3图3/out_fig3_split"
SPLITS_PATH = str(Path(OUTROOT) / "shared_splits_5fold_seed1.npz")
OUTDIR = str(Path(OUTROOT) / "l1_pure_fixed")


# =============================================================================
# Config
# =============================================================================

SEED = 1
MAX_ROUNDS_CV = 20
MAX_ROUNDS_FULL = 30
NITER_PER_ROUND = 8
TOL = 1e-4

COARSE_LAMBDAS = [0.3, 1, 3, 8, 20, 50, 130]
FINE_MULTIPLIERS = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0]
FINE_MIN = 0.05
FINE_MAX = 250.0

PRIMARY_SCORE = "ll_per_entry"  # {"ll_total","ll_per_entry","ll_per_vote"}
PAPER_L1_EDGES_TARGET = 10911


# =============================================================================
# IO + helpers
# =============================================================================

def ensure_dir(p: str) -> Path:
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_float(x, default=np.nan) -> float:
    try:
        y = float(x)
        return y if np.isfinite(y) else default
    except Exception:
        return default


def load_votes(npz_path: str):
    z = np.load(npz_path, allow_pickle=True)
    if "X" in z.files:
        X = z["X"].astype(np.int8)
    else:
        X = z[z.files[0]].astype(np.int8)
    meta = {k: z[k] for k in z.files if k != "X"}
    return X, meta


def load_splits(npz_path: str):
    z = np.load(npz_path, allow_pickle=True)
    splits = []
    for k in range(1, 6):
        for prefix in (f"fold_{k}", f"f{k}", f"fold{k}", f"Fold{k}"):
            trk = f"{prefix}_train"
            tek = f"{prefix}_test"
            if trk in z.files and tek in z.files:
                splits.append((np.array(z[trk], dtype=int), np.array(z[tek], dtype=int)))
                break
    if len(splits) != 5:
        raise RuntimeError(f"Cannot parse 5 folds from {npz_path}. Keys={z.files}")
    return splits


def heldout_pseudologlik_zero_ising(Xtest, W, theta):
    """
    zero-valued Ising pseudo log-likelihood:
      sum_{i,mu} [ x_i h_i - log(1 + 2 cosh(h_i)) ]
    where h_i = sum_j W_ij x_j + theta_i.
    """
    W = np.asarray(W, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    H = W @ Xtest + theta[:, None]
    if not np.all(np.isfinite(H)):
        return np.nan

    a = np.maximum.reduce([np.zeros_like(H), H, -H])
    log_denom = a + np.log(np.exp(-a) + np.exp(H - a) + np.exp(-H - a))
    ll_mat = Xtest * H - log_denom
    if not np.all(np.isfinite(ll_mat)):
        return np.nan
    return float(np.sum(ll_mat))


def compute_scores(Xte, W, theta, theta_valid=True):
    if not theta_valid:
        return np.nan, np.nan, np.nan
    ll_total = heldout_pseudologlik_zero_ising(Xte, W, theta)
    if not np.isfinite(ll_total):
        return np.nan, np.nan, np.nan
    n = Xte.shape[0]
    mtest = Xte.shape[1]
    return float(ll_total), float(ll_total / (n * mtest)), float(ll_total / mtest)


# =============================================================================
# theta / dense extraction
# =============================================================================

def prop_to_numpy_theta(prop, n, g):
    """
    Robust theta extraction for graph-tool 2.98 quirks.
    Returns (theta_vec, meta).
    If theta is non-finite scalar/vector, repairs to zeros and marks invalid_for_scoring=False.
    """
    meta = {
        "source": None,
        "scalar_broadcast": False,
        "nonfinite_scalar_seen": False,
        "nonfinite_repaired": False,
        "valid_for_scoring": True,
    }

    # 1) property .fa / .a
    for attr in ("fa", "a"):
        if hasattr(prop, attr):
            try:
                arr = np.asarray(getattr(prop, attr), dtype=float)
                if arr.ndim == 1 and arr.size == n:
                    meta["source"] = f"theta.{attr}"
                    if not np.all(np.isfinite(arr)):
                        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                        meta["nonfinite_repaired"] = True
                        meta["valid_for_scoring"] = False
                    return arr.copy(), meta
                if arr.ndim == 2 and arr.shape[0] == n and arr.shape[1] == 1:
                    meta["source"] = f"theta.{attr}"
                    arr = arr[:, 0]
                    if not np.all(np.isfinite(arr)):
                        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                        meta["nonfinite_repaired"] = True
                        meta["valid_for_scoring"] = False
                    return arr.copy(), meta
                if arr.ndim == 0:
                    val = float(arr)
                    meta["source"] = f"theta.{attr}_scalar"
                    meta["scalar_broadcast"] = True
                    if np.isfinite(val):
                        return np.full(n, val, dtype=float), meta
                    meta["nonfinite_scalar_seen"] = True
                    meta["nonfinite_repaired"] = True
                    meta["valid_for_scoring"] = False
                    return np.zeros(n, dtype=float), meta
            except Exception:
                pass

    # 2) vertex access
    vals = np.empty(n, dtype=float)
    ok = True
    try:
        for i, v in enumerate(g.vertices()):
            vals[i] = float(prop[v])
    except Exception:
        ok = False
    if ok:
        meta["source"] = "theta[vertex]"
        if not np.all(np.isfinite(vals)):
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            meta["nonfinite_repaired"] = True
            meta["valid_for_scoring"] = False
        return vals, meta

    # 3) scalar fallback
    try:
        val = float(prop)
        meta["source"] = "theta_scalar"
        meta["scalar_broadcast"] = True
        if np.isfinite(val):
            return np.full(n, val, dtype=float), meta
        meta["nonfinite_scalar_seen"] = True
        meta["nonfinite_repaired"] = True
        meta["valid_for_scoring"] = False
        return np.zeros(n, dtype=float), meta
    except Exception:
        meta["source"] = "theta_failed"
        meta["nonfinite_repaired"] = True
        meta["valid_for_scoring"] = False
        return np.zeros(n, dtype=float), meta


def state_to_dense_W_theta(state, n):
    g = state.get_graph()
    xprop = state.get_x()

    W = np.zeros((n, n), dtype=float)
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = safe_float(xprop[e], default=np.nan)
        if not np.isfinite(w):
            w = 0.0
        W[u, v] = w
        W[v, u] = w

    try:
        tprop = state.get_theta()
    except Exception:
        # still allow the run to continue, but mark invalid for scoring
        theta = np.zeros(n, dtype=float)
        meta = {
            "source": "theta_get_failed",
            "scalar_broadcast": False,
            "nonfinite_scalar_seen": False,
            "nonfinite_repaired": True,
            "valid_for_scoring": False,
        }
        return g, xprop, W, theta, meta

    theta, meta = prop_to_numpy_theta(tprop, n=n, g=g)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    if theta.size != n:
        theta = np.zeros(n, dtype=float)
        meta["source"] = str(meta.get("source")) + "|reshape_failed"
        meta["nonfinite_repaired"] = True
        meta["valid_for_scoring"] = False
    return g, xprop, W, theta, meta


def theta_diag(theta, tag, meta):
    theta = np.asarray(theta, dtype=float).reshape(-1)
    return {
        "tag": tag,
        "theta_min": float(np.min(theta)),
        "theta_max": float(np.max(theta)),
        "theta_mean": float(np.mean(theta)),
        "theta_std": float(np.std(theta)),
        "theta_all_zero": bool(np.allclose(theta, 0.0)),
        "theta_n_unique_rounded_12": int(np.unique(np.round(theta, 12)).size),
        "theta_source": str(meta.get("source")),
        "theta_scalar_broadcast": bool(meta.get("scalar_broadcast", False)),
        "theta_nonfinite_scalar_seen": bool(meta.get("nonfinite_scalar_seen", False)),
        "theta_nonfinite_repaired": bool(meta.get("nonfinite_repaired", False)),
        "theta_valid_for_scoring": bool(meta.get("valid_for_scoring", True)),
    }


# =============================================================================
# Pure-L1-ish inference (no SBM in inference objective)
# =============================================================================

def update_entropy_args_pure_l1(state, lam):
    """
    Practical 'pure L1' in graph-tool 2.98:
    - disable SBM term
    - keep latent_edges=True so edge_mcmc_sweep can actually sample/add edges
    - disable xdist/tdist DL so xl1 acts as the L1 weight penalty
    """
    kwargs = dict(
        sbm=False,
        latent_edges=True,
        xdist=False,
        tdist=[False],
        xdist_uniform=False,
        tdist_uniform=[False],
        xl1=float(lam),
        tl1=[0.0],
    )
    state.update_entropy_args(**kwargs)
    return kwargs


def one_round_pure_l1(state, niter):
    entropy_args = state.get_entropy_args()

    # graph-tool 2.98:
    # edge_mcmc_sweep supports puniform / pedge / pnearby
    # not "pedges"
    ret = state.edge_mcmc_sweep(
        beta=np.inf,
        niter=niter,
        puniform=1.0,
        pedge=0.0,
        pnearby=0.0,
        pcandidates=0.0,
        entropy_args=entropy_args,
    )

    if isinstance(ret, (tuple, list)):
        dS_e = float(ret[0])
        nmoves_e = int(ret[1]) if len(ret) > 1 else -1
    else:
        dS_e = float(ret)
        nmoves_e = -1

    dS_t = 0.0
    if hasattr(state, "theta_mcmc_sweep"):
        try:
            ret2 = state.theta_mcmc_sweep(
                beta=np.inf,
                niter=niter,
                entropy_args=entropy_args,
            )
            dS_t = float(ret2[0]) if isinstance(ret2, (tuple, list)) else float(ret2)
        except Exception:
            dS_t = 0.0

    return dS_e, dS_t, (dS_e + dS_t), nmoves_e

def fit_l1_pure(X, lam, max_rounds, niter, tol, tag):
    state = gt.PseudoIsingBlockState(
        X,
        has_zero=True,
        directed=False,
        self_loops=False,
        disable_xdist=True,
        disable_tdist=True,
    )

    entropy_args_used = update_entropy_args_pure_l1(state, lam)

    logs = []
    prev_abs = None
    for r in range(1, max_rounds + 1):
        dS_e, dS_t, dS, nmoves_e = one_round_pure_l1(state, niter=niter)
        E = int(state.get_graph().num_edges())
        logs.append({
            "round": r,
            "edges": E,
            "nmoves_edges": nmoves_e,
            "dS_edges": dS_e,
            "dS_theta": dS_t,
            "dS_total": dS,
        })
        print(
            f"[{tag}] round={r:02d} dS_total={dS:.6g}  E={E}  |  "
            f"dS_edges={dS_e:.6g}, dS_theta={dS_t:.6g}, nmoves_edges={nmoves_e}"
        )

        if abs(dS) < tol:
            break
        if prev_abs is not None and abs(abs(dS) - prev_abs) < tol * 0.1:
            break
        prev_abs = abs(dS)

    return state, pd.DataFrame(logs), entropy_args_used


# =============================================================================
# Post-hoc SBM for colors (panel b)
# =============================================================================

def fit_sbm_for_colors(g):
    if g.num_edges() == 0:
        return None, np.zeros(g.num_vertices(), dtype=int)
    bstate = gt.minimize_nested_blockmodel_dl(g)
    if hasattr(bstate, "levels"):
        base = bstate.levels[0]
        blocks = base.get_blocks()
    else:
        blocks = bstate.get_blocks()
    out = np.empty(g.num_vertices(), dtype=int)
    for i, v in enumerate(g.vertices()):
        out[i] = int(blocks[v])
    return bstate, out


def make_positions(g, blocks=None):
    if g.num_edges() == 0:
        return np.zeros((g.num_vertices(), 2), dtype=float)

    if blocks is not None:
        vp = g.new_vp("int")
        for i, v in enumerate(g.vertices()):
            vp[v] = int(blocks[i])
        pos = gt.sfdp_layout(g, groups=vp, gamma=0.06)
    else:
        pos = gt.sfdp_layout(g, gamma=0.06)

    out = np.zeros((g.num_vertices(), 2), dtype=float)
    for i, v in enumerate(g.vertices()):
        p = pos[v]
        out[i, 0] = float(p[0])
        out[i, 1] = float(p[1])
    return out


# =============================================================================
# Lambda selection
# =============================================================================

def build_lambda_fine(best_lam):
    vals = []
    for m in FINE_MULTIPLIERS:
        v = best_lam * m
        if FINE_MIN <= v <= FINE_MAX:
            vals.append(v)
    return sorted(set(float(f"{x:.6g}") for x in vals))


def build_curve(df):
    if len(df) == 0:
        return pd.DataFrame()
    grp = df.groupby("lambda", as_index=False).agg(
        mean_heldout_loglik_total=("heldout_loglik_total", "mean"),
        std_heldout_loglik_total=("heldout_loglik_total", "std"),
        mean_heldout_loglik_per_entry=("heldout_loglik_per_entry", "mean"),
        std_heldout_loglik_per_entry=("heldout_loglik_per_entry", "std"),
        mean_heldout_loglik_per_vote=("heldout_loglik_per_vote", "mean"),
        std_heldout_loglik_per_vote=("heldout_loglik_per_vote", "std"),
        mean_edges=("edges", "mean"),
        std_edges=("edges", "std"),
        any_theta_invalid=("theta_valid_for_scoring", lambda s: bool((~s.astype(bool)).any())),
    ).sort_values("lambda").reset_index(drop=True)
    return grp


def pick_best_lambda(curve_df):
    col_map = {
        "ll_total": "mean_heldout_loglik_total",
        "ll_per_entry": "mean_heldout_loglik_per_entry",
        "ll_per_vote": "mean_heldout_loglik_per_vote",
    }
    score_col = col_map[PRIMARY_SCORE]

    if len(curve_df) == 0:
        raise RuntimeError("Empty CV curve; cannot pick lambda.")

    finite = curve_df[np.isfinite(curve_df[score_col].values)].copy()
    if len(finite) > 0:
        idx = finite[score_col].idxmax()
        return float(curve_df.loc[idx, "lambda"]), "by_score"

    tmp = curve_df.copy()
    tmp["edge_dist"] = np.abs(tmp["mean_edges"] - PAPER_L1_EDGES_TARGET)
    idx = tmp["edge_dist"].idxmin()
    return float(tmp.loc[idx, "lambda"]), "by_edge_fallback"


# =============================================================================
# Main
# =============================================================================

def main():
    np.random.seed(SEED)
    outdir = ensure_dir(OUTDIR)

    X, meta = load_votes(NPZ_PATH)
    N, M = X.shape
    splits = load_splits(SPLITS_PATH)

    names = meta.get("names", np.array([f"v{i}" for i in range(N)], dtype=object))
    parties = meta.get("parties", np.array([""] * N, dtype=object))

    print("=" * 96)
    print("[L1 PURE] fivefold CV (pure L1, no SBM/MDL structure terms in inference)")
    print(f"[data] X.shape = {X.shape}")
    print(f"[splits] {SPLITS_PATH}")
    print(f"[primary score] {PRIMARY_SCORE}")
    print(f"[coarse lambdas] {COARSE_LAMBDAS}")
    print("=" * 96)

    theta_diag_rows = []
    all_rows = []

    def eval_lambdas(lams, stage_name):
        nonlocal theta_diag_rows, all_rows
        for lam in lams:
            print("\n" + "-" * 96)
            print(f"[{stage_name}] lambda = {lam}")
            for fi, (train_idx, test_idx) in enumerate(splits, start=1):
                Xtr = X[:, train_idx]
                Xte = X[:, test_idx]
                print(f"[cv] fold={fi}/5 trainM={Xtr.shape[1]} testM={Xte.shape[1]}")

                state, logs_df, entropy_args_used = fit_l1_pure(
                    Xtr, lam=lam, max_rounds=MAX_ROUNDS_CV, niter=NITER_PER_ROUND,
                    tol=TOL, tag=f"l1pure-f{fi}-lam{lam}"
                )

                g, xprop, W, theta, theta_meta = state_to_dense_W_theta(state, N)
                ll_total, ll_per_entry, ll_per_vote = compute_scores(
                    Xte, W, theta, theta_valid=bool(theta_meta.get("valid_for_scoring", True))
                )

                theta_diag_rows.append(theta_diag(theta, tag=f"{stage_name}_fold{fi}_lam{lam}", meta=theta_meta))

                all_rows.append({
                    "stage": stage_name,
                    "lambda": float(lam),
                    "fold": fi,
                    "trainM": int(Xtr.shape[1]),
                    "testM": int(Xte.shape[1]),
                    "edges": int(g.num_edges()),
                    "heldout_loglik_total": ll_total,
                    "heldout_loglik_per_entry": ll_per_entry,
                    "heldout_loglik_per_vote": ll_per_vote,
                    "theta_source": theta_meta.get("source"),
                    "theta_scalar_broadcast": bool(theta_meta.get("scalar_broadcast", False)),
                    "theta_nonfinite_scalar_seen": bool(theta_meta.get("nonfinite_scalar_seen", False)),
                    "theta_nonfinite_repaired": bool(theta_meta.get("nonfinite_repaired", False)),
                    "theta_valid_for_scoring": bool(theta_meta.get("valid_for_scoring", True)),
                    "entropy_args_used": json.dumps(entropy_args_used, ensure_ascii=False),
                    "last_round": int(logs_df["round"].iloc[-1]) if len(logs_df) else 0,
                    "last_dS_total": float(logs_df["dS_total"].iloc[-1]) if len(logs_df) else np.nan,
                    "last_nmoves_edges": int(logs_df["nmoves_edges"].iloc[-1]) if len(logs_df) else 0,
                })

    # stage 1: coarse
    eval_lambdas(COARSE_LAMBDAS, "coarse")
    all_df = pd.DataFrame(all_rows)
    all_df.to_csv(outdir / "l1_cv_all_folds.csv", index=False)

    coarse_curve = build_curve(all_df[all_df["stage"] == "coarse"])
    coarse_curve.to_csv(outdir / "l1_cv_curve_coarse.csv", index=False)

    best_coarse_lam, how1 = pick_best_lambda(coarse_curve)
    print("\n" + "=" * 96)
    print(f"[coarse] best lambda = {best_coarse_lam}  ({how1})")
    print("=" * 96)

    # stage 2: fine
    fine_lams = build_lambda_fine(best_coarse_lam)
    already = set(np.round(coarse_curve["lambda"].astype(float).values, 12)) if len(coarse_curve) else set()
    fine_lams = [x for x in fine_lams if np.round(x, 12) not in already]
    if fine_lams:
        print("\n" + "=" * 96)
        print(f"[fine] lambdas = {fine_lams}")
        print("=" * 96)
        eval_lambdas(fine_lams, "fine")
        all_df = pd.DataFrame(all_rows)
        all_df.to_csv(outdir / "l1_cv_all_folds.csv", index=False)

    curve = build_curve(all_df)
    curve.to_csv(outdir / "l1_cv_curve.csv", index=False)

    best_lam, how2 = pick_best_lambda(curve)
    print("\n" + "=" * 96)
    print(f"[final] best lambda = {best_lam}  ({how2})")
    print("=" * 96)

    # full refit
    print("\n" + "=" * 96)
    print(f"[full] refit pure L1 with lambda={best_lam}")
    print("=" * 96)

    state_full, logs_full, entropy_args_used_full = fit_l1_pure(
        X, lam=best_lam, max_rounds=MAX_ROUNDS_FULL, niter=NITER_PER_ROUND,
        tol=TOL, tag=f"l1pure-full-lam{best_lam}"
    )
    logs_full.to_csv(outdir / "l1_full_round_logs.csv", index=False)

    g, xprop, W, theta, theta_meta_full = state_to_dense_W_theta(state_full, N)

    rows_edges = []
    for e in g.edges():
        rows_edges.append({
            "u": int(e.source()),
            "v": int(e.target()),
            "weight": float(xprop[e]),
            "name_u": str(names[int(e.source())]),
            "name_v": str(names[int(e.target())]),
        })
    df_edges = pd.DataFrame(rows_edges, columns=["u", "v", "weight", "name_u", "name_v"])
    df_edges.to_csv(outdir / "l1_full_edges.csv", index=False)

    weights = np.array([float(xprop[e]) for e in g.edges()], dtype=float)
    np.save(outdir / "l1_weights.npy", weights)

    print("\n" + "=" * 96)
    print("[SBM] fit SBM on inferred L1 graph for block colors (post-hoc)")
    print("=" * 96)
    bstate, blocks = fit_sbm_for_colors(g)
    pos_arr = make_positions(g, blocks=blocks)
    np.save(outdir / "l1_positions.npy", pos_arr)

    df_nodes = pd.DataFrame({
        "idx": np.arange(N),
        "name": names,
        "party": parties,
        "block": blocks,
        "theta": theta,
    })
    df_nodes.to_csv(outdir / "l1_node_blocks.csv", index=False)

    theta_diag_rows.append(theta_diag(theta, tag="full", meta=theta_meta_full))
    pd.DataFrame(theta_diag_rows).to_csv(outdir / "l1_theta_diagnostics.csv", index=False)

    nneg = int((df_edges["weight"] < 0).sum()) if len(df_edges) else 0
    npos = int((df_edges["weight"] > 0).sum()) if len(df_edges) else 0
    nzero = int((df_edges["weight"] == 0).sum()) if len(df_edges) else 0

    summary = {
        "npz_path": NPZ_PATH,
        "shape": [int(N), int(M)],
        "value_counts": {str(v): int(c) for v, c in zip(*np.unique(X, return_counts=True))},
        "splits_path": SPLITS_PATH,
        "pure_l1_settings_note": "Inference disables sbm, but keeps latent_edges=True so graph-tool can update/add edges. SBM is fitted post-hoc only for colors.",
        "scan": {
            "coarse_lambdas": COARSE_LAMBDAS,
            "fine_multipliers": FINE_MULTIPLIERS,
            "fine_bounds": [FINE_MIN, FINE_MAX],
            "best_coarse_lambda": float(best_coarse_lam),
            "best_lambda": float(best_lam),
            "selection_method": how2,
            "primary_score": PRIMARY_SCORE,
        },
        "cv_any_theta_invalid": bool(curve["any_theta_invalid"].any()) if len(curve) else False,
        "full": {
            "best_lambda": float(best_lam),
            "edges": int(g.num_edges()),
            "n_negative_edges": nneg,
            "n_positive_edges": npos,
            "n_zero_edges": nzero,
            "theta": theta_diag(theta, tag="full", meta=theta_meta_full),
            "entropy_args_used_full": entropy_args_used_full,
            "last_round": int(logs_full["round"].iloc[-1]) if len(logs_full) else 0,
            "last_dS_total": float(logs_full["dS_total"].iloc[-1]) if len(logs_full) else np.nan,
            "last_nmoves_edges": int(logs_full["nmoves_edges"].iloc[-1]) if len(logs_full) else 0,
            "n_blocks_posthoc_sbm": int(np.unique(blocks).size) if len(blocks) else 0,
        },
        "paper_target_hint": {
            "l1_edges_approx": PAPER_L1_EDGES_TARGET,
            "note": "If CV scores are invalid due to theta issues, selection falls back to edge-count closeness to the paper target."
        }
    }
    (outdir / "l1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 96)
    print("[done] L1 PURE FIXED finished")
    print(f"[save] {outdir}")
    print(f"[best_lambda] {best_lam} ({how2})")
    print(f"[full_edges] {int(g.num_edges())}  (paper target ~{PAPER_L1_EDGES_TARGET})")
    print(
        f"[theta] source={theta_meta_full.get('source')}, scalar_broadcast={theta_meta_full.get('scalar_broadcast')}, "
        f"nonfinite_repaired={theta_meta_full.get('nonfinite_repaired')}, valid_for_scoring={theta_meta_full.get('valid_for_scoring')}"
    )
    if summary["cv_any_theta_invalid"]:
        print("[WARN] Some CV folds had invalid theta -> held-out scores may be unreliable. Check l1_theta_diagnostics.csv.")
    print("=" * 96)


if __name__ == "__main__":
    main()
