#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fig.3 里的 MDL without SBM。

输出
----
out_fig3_split/mdl/
    mdl_cv_all_folds.csv
    mdl_summary.json
    mdl_full_edges.csv
    mdl_weights.npy
"""

import os
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import json
import numpy as np
import pandas as pd
import graph_tool.all as gt

NPZ_PATH = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz"
OUTROOT = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.3复现图3/3.3图3/out_fig3_split"
SPLIT_PATH = str(Path(OUTROOT) / "shared_splits_5fold_seed1.npz")
OUTDIR = str(Path(OUTROOT) / "mdl")

SEED = 1
MAX_ROUNDS = 40
NITER_PER_ROUND = 8
TOL = 1e-4


def make_outdir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_votes(npz_path: str):
    z = np.load(npz_path, allow_pickle=True)
    X = z["X"].astype(np.int8) if "X" in z.files else z[z.files[0]].astype(np.int8)
    meta = {k: z[k] for k in z.files if k != "X"}
    return X, meta


def load_shared_splits(path: str):
    z = np.load(path, allow_pickle=True)
    n_folds = int(z["n_folds"][0])
    folds = []
    for i in range(1, n_folds + 1):
        folds.append((z[f"fold_{i}_train"].astype(int), z[f"fold_{i}_test"].astype(int)))
    return folds


def safe_float(x, default=0.0):
    try:
        y = float(x)
        return y if np.isfinite(y) else default
    except Exception:
        return default


def prop_to_numpy(prop, n=None, g=None, default=0.0):
    for attr in ("fa", "a"):
        if hasattr(prop, attr):
            try:
                arr = np.asarray(getattr(prop, attr), dtype=float)
                if arr.ndim == 1 and (n is None or arr.size == n):
                    return arr.copy()
                if arr.ndim == 2 and arr.shape[1] == 1 and (n is None or arr.shape[0] == n):
                    return arr[:, 0].copy()
                if arr.ndim == 0:
                    return np.full(n, float(arr), dtype=float) if n is not None else np.asarray([float(arr)])
            except Exception:
                pass
    if g is not None and n is not None:
        try:
            vals = np.empty(n, dtype=float)
            for i, v in enumerate(g.vertices()):
                vals[i] = float(prop[v])
            return vals
        except Exception:
            pass
    try:
        val = float(prop)
        return np.full(n, val, dtype=float) if n is not None else np.asarray([val])
    except Exception:
        return np.full(n, float(default), dtype=float) if n is not None else np.asarray([float(default)])


def state_to_dense(state, n):
    g = state.get_graph()
    xprop = state.get_x()
    W = np.zeros((n, n), dtype=float)
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = safe_float(xprop[e], default=0.0)
        W[u, v] = w
        W[v, u] = w
    try:
        tprop = state.get_theta()
    except Exception:
        tprop = 0.0
    theta = prop_to_numpy(tprop, n=n, g=g, default=0.0).astype(float).reshape(-1)
    if theta.size == 1:
        theta = np.full(n, float(theta[0]), dtype=float)
    elif theta.size != n:
        theta = np.zeros(n, dtype=float)
    W = np.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
    theta = np.nan_to_num(theta, nan=0.0, posinf=0.0, neginf=0.0)
    return g, xprop, W, theta


def heldout_pseudologlik_zero_ising(Xtest, W, theta):
    W = np.asarray(W, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    W = np.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
    theta = np.nan_to_num(theta, nan=0.0, posinf=0.0, neginf=0.0)
    if theta.size == 1:
        theta = np.full(W.shape[0], float(theta[0]), dtype=float)
    H = W @ Xtest + theta[:, None]
    a = np.maximum.reduce([np.zeros_like(H), H, -H])
    log_denom = a + np.log(np.exp(-a) + np.exp(H - a) + np.exp(-H - a))
    return float(np.sum(Xtest * H - log_denom))


def greedy_fit_state(state, max_rounds=20, niter=8, tol=1e-5, tag="fit"):
    hist = []
    prev_abs = None
    for r in range(1, max_rounds + 1):
        ret = state.mcmc_sweep(beta=np.inf, niter=niter)
        delta = float(ret[0])
        hist.append(delta)
        E = int(state.get_graph().num_edges())
        print(f"[{tag}] round={r:02d}  delta={delta:.6g}  E={E}")
        if abs(delta) < tol:
            break
        if prev_abs is not None and abs(abs(delta) - prev_abs) < tol * 0.1:
            break
        prev_abs = abs(delta)
    return hist


def fit_mdl_no_sbm(X, tag="mdl"):
    state = gt.PseudoIsingBlockState(
        X,
        has_zero=True,
        directed=False,
        self_loops=False,
        nested=False,
    )
    try:
        state.update_entropy_args(sbm=False)
    except Exception:
        pass
    hist = greedy_fit_state(state, max_rounds=MAX_ROUNDS, niter=NITER_PER_ROUND, tol=TOL, tag=tag)
    return state, hist


def graph_to_edges(g, xprop, names=None):
    rows = []
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = safe_float(xprop[e], default=0.0)
        row = {"u": u, "v": v, "weight": w}
        if names is not None:
            row["name_u"] = str(names[u])
            row["name_v"] = str(names[v])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    np.random.seed(SEED)
    outdir = make_outdir(OUTDIR)
    X, meta = load_votes(NPZ_PATH)
    folds = load_shared_splits(SPLIT_PATH)
    N, M = X.shape
    names = meta.get("names", np.array([f"v{i}" for i in range(N)], dtype=object))

    print("=" * 88)
    print("[MDL] fivefold CV without SBM")
    print(f"[data] X.shape = {X.shape}")
    print("=" * 88)

    rows = []
    for k, (tr, te) in enumerate(folds, start=1):
        Xtr = X[:, tr]
        Xte = X[:, te]
        print("\n" + "-" * 88)
        print(f"[cv-mdl] fold={k}/5 trainM={Xtr.shape[1]} testM={Xte.shape[1]}")
        state, hist = fit_mdl_no_sbm(Xtr, tag=f"mdl-f{k}")
        g, xprop, W, theta = state_to_dense(state, N)
        ll = heldout_pseudologlik_zero_ising(Xte, W, theta)
        rows.append({
            "fold": k,
            "heldout_loglik": float(ll),
            "edges": int(g.num_edges()),
            "last_delta": float(hist[-1]) if hist else np.nan,
        })

    df_cv = pd.DataFrame(rows)

    print("\n" + "=" * 88)
    print("[MDL] full-data fit")
    print("=" * 88)
    mdl_state, mdl_hist = fit_mdl_no_sbm(X, tag="mdl-full")
    mdl_g, mdl_xprop, mdl_W, mdl_theta = state_to_dense(mdl_state, N)
    df_edges = graph_to_edges(mdl_g, mdl_xprop, names=names)

    df_cv.to_csv(outdir / "mdl_cv_all_folds.csv", index=False)
    df_edges.to_csv(outdir / "mdl_full_edges.csv", index=False)
    np.save(outdir / "mdl_weights.npy", df_edges["weight"].to_numpy(dtype=float))

    summary = {
        "npz_path": NPZ_PATH,
        "split_path": SPLIT_PATH,
        "shape": [int(N), int(M)],
        "full_edges": int(mdl_g.num_edges()),
        "cv_mean": float(df_cv["heldout_loglik"].mean()),
        "cv_std": float(df_cv["heldout_loglik"].std(ddof=1)),
        "full_fit_deltas": [float(x) for x in mdl_hist],
    }
    (outdir / "mdl_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 88)
    print("[done] MDL finished")
    print(f"[save] {outdir}")
    print(f"[MDL] full edges = {int(mdl_g.num_edges())}")
    print("=" * 88)


if __name__ == "__main__":
    main()
