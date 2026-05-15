#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fig.3 的 MDL + SBM（稳健修正版）
---------------------------------
在你当前版本基础上，主要修复：
1. held-out 同时输出 all-entry 与 nonzero-only 两套分数；
2. state.get_theta() 若出现 NaN/Inf，不再直接崩溃，而是记录诊断并做稳健修复；
3. 保存 theta 非有限值个数、修复方式，方便判断是否是 graph-tool 某个 sweep 导致；
4. 输出更完整的 round log / theta diagnostics / summary。

输出
----
out_fig3_split/mdl_sbm/
    mdl_sbm_cv_all_folds.csv
    mdl_sbm_cv_curve.csv
    mdl_sbm_summary.json
    mdl_sbm_full_edges.csv
    mdl_sbm_node_blocks.csv
    mdl_sbm_positions.npy
    mdl_sbm_weights.npy
    mdl_sbm_weight_categories.csv
    mdl_sbm_theta_diagnostics.csv
    mdl_sbm_full_round_logs.csv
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

# ============================================================
# 固定路径
# ============================================================
NPZ_PATH = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz"
OUTROOT = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.3复现图3/3.3图3/out_fig3_split"
SPLIT_PATH = str(Path(OUTROOT) / "shared_splits_5fold_seed1.npz")
OUTDIR = str(Path(OUTROOT) / "mdl_sbm")

SEED = 1
CV_MAX_ROUNDS = 20
FULL_MAX_ROUNDS = 25
NITER_PER_ROUND = 8
TOL = 1e-4

# 若 theta 中出现 NaN/Inf，是否自动修复继续跑
REPAIR_NONFINITE_THETA = True
# 修复策略："median" | "zero"
THETA_REPAIR_MODE = "median"
# 若为 True，则对修复后的 theta 做轻度裁剪，避免极端值污染 held-out
CLIP_REPAIRED_THETA = True
THETA_CLIP_ABS = 50.0

# 每轮尝试的额外 sweep；不同 graph-tool 版本支持不同，代码会自动 try/except
OPTIONAL_SWEEPS = [
    "theta_mcmc_sweep",
    "theta_multiflip_mcmc_sweep",
    "xvals_sweep",
    "tvals_sweep",
    "xdelta_mcmc_sweep",
    "tdelta_mcmc_sweep",
]

# 使用哪个分数作为主汇总；论文图 3(d) 更像 average，而不是 raw total
PRIMARY_SCORE = "ll_per_entry"


# ============================================================
# 基础工具
# ============================================================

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


def prop_to_numpy_checked(prop, n=None, g=None, name="prop", allow_scalar_broadcast=False):
    """
    尽量严格提取 graph-tool property map。
    若 allow_scalar_broadcast=True，则允许 0 维标量广播成长度 n 的向量，
    并返回元信息说明发生了广播。
    """
    meta = {"source": None, "scalar_broadcast": False}

    for attr in ("fa", "a"):
        if hasattr(prop, attr):
            arr = np.asarray(getattr(prop, attr), dtype=float)
            if arr.ndim == 1 and (n is None or arr.size == n):
                meta["source"] = f"{name}.{attr}"
                return arr.copy(), meta
            if arr.ndim == 2 and arr.shape[1] == 1 and (n is None or arr.shape[0] == n):
                meta["source"] = f"{name}.{attr}"
                return arr[:, 0].copy(), meta
            if arr.ndim == 0:
                if allow_scalar_broadcast and n is not None:
                    meta["source"] = f"{name}.{attr}_scalar"
                    meta["scalar_broadcast"] = True
                    return np.full(n, float(arr), dtype=float), meta
                raise RuntimeError(f"{name} was returned as scalar, not a node-length vector.")

    if g is not None and n is not None:
        vals = np.empty(n, dtype=float)
        ok = True
        try:
            for i, v in enumerate(g.vertices()):
                vals[i] = float(prop[v])
        except Exception:
            ok = False
        if ok:
            meta["source"] = f"{name}[vertex]"
            return vals, meta

    if allow_scalar_broadcast:
        try:
            val = float(prop)
            if np.isfinite(val) and n is not None:
                meta["source"] = f"{name}_scalar"
                meta["scalar_broadcast"] = True
                return np.full(n, val, dtype=float), meta
        except Exception:
            pass

    raise RuntimeError(f"Failed to extract {name} as a length-{n} vector.")


def repair_theta(theta, mode="median", clip_abs=None):
    """
    对 NaN/Inf theta 做稳健修复。
    返回 repaired_theta, info_dict
    """
    theta = np.asarray(theta, dtype=float).reshape(-1).copy()
    finite_mask = np.isfinite(theta)
    n_nonfinite = int((~finite_mask).sum())

    info = {
        "theta_nonfinite_count": n_nonfinite,
        "theta_repaired": False,
        "theta_repair_mode": "none",
        "theta_clip_abs": float(clip_abs) if clip_abs is not None else np.nan,
    }

    if n_nonfinite == 0:
        if clip_abs is not None:
            theta = np.clip(theta, -clip_abs, clip_abs)
            info["theta_repair_mode"] = "clip_only"
        return theta, info

    if not REPAIR_NONFINITE_THETA:
        raise RuntimeError("Non-finite values found in theta and REPAIR_NONFINITE_THETA=False.")

    if finite_mask.any():
        if mode == "median":
            fill_value = float(np.median(theta[finite_mask]))
        elif mode == "zero":
            fill_value = 0.0
        else:
            raise ValueError(f"Unknown THETA_REPAIR_MODE: {mode}")
    else:
        fill_value = 0.0
        mode = "all_nonfinite_to_zero"

    theta[~finite_mask] = fill_value
    if clip_abs is not None:
        theta = np.clip(theta, -clip_abs, clip_abs)
        info["theta_repair_mode"] = f"{mode}+clip"
    else:
        info["theta_repair_mode"] = str(mode)

    info["theta_repaired"] = True
    info["theta_fill_value"] = float(fill_value)
    return theta, info


def state_to_dense_checked(state, n):
    """
    提取 W 和 theta。
    对当前 graph-tool 版本里 get_theta() 返回标量的情况，允许广播。
    若 theta 中出现 NaN/Inf，则记录诊断并做修复，不再直接崩溃。
    """
    g = state.get_graph()
    xprop = state.get_x()

    W = np.zeros((n, n), dtype=float)
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = safe_float(xprop[e], default=np.nan)
        if not np.isfinite(w):
            raise RuntimeError("Encountered non-finite edge weight while extracting W.")
        W[u, v] = w
        W[v, u] = w

    try:
        tprop = state.get_theta()
    except Exception as e:
        raise RuntimeError(f"state.get_theta() failed: {e}")

    theta, theta_meta = prop_to_numpy_checked(
        tprop, n=n, g=g, name="theta", allow_scalar_broadcast=True
    )
    theta = np.asarray(theta, dtype=float).reshape(-1)
    if theta.size != n:
        raise RuntimeError(f"theta length mismatch: got {theta.size}, expected {n}")

    # 这里不再直接报错，而是修复并记录
    theta, repair_info = repair_theta(
        theta,
        mode=THETA_REPAIR_MODE,
        clip_abs=THETA_CLIP_ABS if CLIP_REPAIRED_THETA else None,
    )
    theta_meta.update(repair_info)

    if not np.all(np.isfinite(theta)):
        raise RuntimeError("Theta is still non-finite after repair.")

    return g, xprop, W, theta, theta_meta


def theta_diagnostics(theta: np.ndarray, tag: str, theta_meta=None):
    theta = np.asarray(theta, dtype=float).reshape(-1)
    theta_meta = theta_meta or {}
    return {
        "tag": tag,
        "theta_min": float(np.min(theta)),
        "theta_max": float(np.max(theta)),
        "theta_mean": float(np.mean(theta)),
        "theta_std": float(np.std(theta)),
        "theta_all_zero": bool(np.allclose(theta, 0.0)),
        "theta_n_unique_rounded_12": int(np.unique(np.round(theta, 12)).size),
        "theta_source": str(theta_meta.get("source")),
        "theta_scalar_broadcast": bool(theta_meta.get("scalar_broadcast", False)),
        "theta_nonfinite_count": int(theta_meta.get("theta_nonfinite_count", 0)),
        "theta_repaired": bool(theta_meta.get("theta_repaired", False)),
        "theta_repair_mode": str(theta_meta.get("theta_repair_mode", "none")),
        "theta_clip_abs": float(theta_meta.get("theta_clip_abs", np.nan)),
        "theta_fill_value": float(theta_meta.get("theta_fill_value", np.nan)) if "theta_fill_value" in theta_meta else np.nan,
    }


def heldout_scores_zero_ising(Xtest, W, theta):
    """
    返回两套 held-out 分数：
      - all-entry：所有 test entries 都计分（包括 x=0）
      - nonzero-only：只对 Xtest != 0 的条目计分
    并返回 total / per-entry / per-vote。
    """
    W = np.asarray(W, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(-1)

    if W.shape[0] != W.shape[1]:
        raise ValueError("W must be square.")
    if theta.size != W.shape[0]:
        raise ValueError(f"theta size mismatch: {theta.size} vs {W.shape[0]}")

    H = W @ Xtest + theta[:, None]
    if not np.all(np.isfinite(H)):
        raise RuntimeError("Non-finite H encountered in held-out scoring.")

    # stable log(1 + exp(H) + exp(-H)) = log(1 + 2 cosh(H))
    a = np.maximum.reduce([np.zeros_like(H), H, -H])
    log_denom = a + np.log(np.exp(-a) + np.exp(H - a) + np.exp(-H - a))
    ll_mat = Xtest * H - log_denom
    if not np.all(np.isfinite(ll_mat)):
        raise RuntimeError("Non-finite log-likelihood matrix encountered.")

    n, mtest = Xtest.shape
    n_entries = int(n * mtest)

    ll_total = float(np.sum(ll_mat))
    ll_per_entry = float(ll_total / n_entries)
    ll_per_vote = float(ll_total / mtest)

    mask_nz = (Xtest != 0)
    n_nonzero = int(mask_nz.sum())
    frac_nonzero = float(n_nonzero / n_entries) if n_entries > 0 else np.nan

    if n_nonzero > 0:
        ll_total_nz = float(np.sum(ll_mat[mask_nz]))
        ll_per_entry_nz = float(ll_total_nz / n_nonzero)
        ll_per_vote_nz = float(ll_total_nz / mtest)
    else:
        ll_total_nz = np.nan
        ll_per_entry_nz = np.nan
        ll_per_vote_nz = np.nan

    return {
        "ll_total": ll_total,
        "ll_per_entry": ll_per_entry,
        "ll_per_vote": ll_per_vote,
        "ll_total_nonzero": ll_total_nz,
        "ll_per_entry_nonzero": ll_per_entry_nz,
        "ll_per_vote_nonzero": ll_per_vote_nz,
        "n_entries": n_entries,
        "n_nonzero": n_nonzero,
        "frac_nonzero": frac_nonzero,
    }


def call_sweep_with_fallback(state, method_name: str, niter: int):
    """尝试用多种参数调用 graph-tool 的 sweep 方法；成功则返回 float delta，失败返回 None。"""
    if not hasattr(state, method_name):
        return None

    method = getattr(state, method_name)
    call_variants = [
        {"beta": np.inf, "niter": niter},
        {"niter": niter},
        {"beta": np.inf},
        {},
    ]

    for kwargs in call_variants:
        try:
            ret = method(**kwargs)
            if isinstance(ret, (tuple, list)) and len(ret) > 0:
                return safe_float(ret[0], default=0.0)
            return safe_float(ret, default=0.0)
        except TypeError:
            continue
        except Exception:
            continue
    return None


def get_edge_categories_from_state(state, df_edges=None):
    """优先直接从 state 读取离散权重类别；失败再从 edge list 回退。"""
    xvals = None
    xhist = None

    if hasattr(state, "get_xvals"):
        try:
            xvals = np.asarray(state.get_xvals(), dtype=float).reshape(-1)
        except Exception:
            xvals = None
    if hasattr(state, "get_xhist"):
        try:
            xhist = np.asarray(state.get_xhist(), dtype=float).reshape(-1)
        except Exception:
            xhist = None

    if xvals is not None and xhist is not None and xvals.size == xhist.size and xvals.size > 0:
        out = pd.DataFrame({"weight": xvals, "count": xhist.astype(int)})
        return out.sort_values("weight").reset_index(drop=True), True

    if df_edges is None or df_edges.empty:
        return pd.DataFrame(columns=["weight", "count"]), False

    cats = df_edges["weight"].round(12).value_counts().sort_index().reset_index()
    cats.columns = ["weight", "count"]
    return cats, False


def graph_to_edges(g, xprop, names=None):
    rows = []
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = safe_float(xprop[e], default=np.nan)
        if not np.isfinite(w):
            raise RuntimeError("Non-finite edge weight while exporting edges.")
        row = {"u": u, "v": v, "weight": w}
        if names is not None:
            row["name_u"] = str(names[u])
            row["name_v"] = str(names[v])
        rows.append(row)
    return pd.DataFrame(rows)


def get_blocks_from_state(state, n):
    bs = state.get_block_state()
    if hasattr(bs, "levels"):
        base = bs.levels[0]
        blocks = base.get_blocks()
    else:
        base = bs
        blocks = base.get_blocks()
    blocks, _ = prop_to_numpy_checked(blocks, n=n, g=state.get_graph(), name="blocks", allow_scalar_broadcast=False)
    blocks = blocks.astype(int)
    return blocks, base


def extract_positions(pos_prop, n):
    pos = np.zeros((n, 2), dtype=float)
    ok = False
    try:
        for i in range(n):
            xy = pos_prop[i]
            pos[i, 0] = float(xy[0])
            pos[i, 1] = float(xy[1])
        ok = True
    except Exception:
        pass

    if not ok:
        try:
            pos = np.asarray(pos_prop.fa, dtype=float).reshape(n, 2)
            ok = True
        except Exception:
            pass

    if not ok or not np.all(np.isfinite(pos)):
        raise RuntimeError("Failed to extract finite positions from layout.")
    return pos


# ============================================================
# 优化部分
# ============================================================

def one_mdl_round(state, niter: int, use_optional=True):
    """一轮优化：主 mcmc + 可选的 theta/xvals/tvals/delta 更新。"""
    deltas = {}

    base = call_sweep_with_fallback(state, "mcmc_sweep", niter=niter)
    if base is None:
        raise RuntimeError("state.mcmc_sweep() could not be executed.")
    deltas["mcmc_sweep"] = base

    if use_optional:
        for name in OPTIONAL_SWEEPS:
            d = call_sweep_with_fallback(state, name, niter=max(1, niter // 2))
            if d is not None:
                deltas[name] = d

    total_delta = float(np.sum(list(deltas.values()))) if deltas else 0.0
    return total_delta, deltas


def fit_mdl_sbm(X, tag="mdl+sbm", max_rounds=20, niter=8, tol=1e-4, use_optional=True):
    state = gt.PseudoIsingBlockState(
        X,
        has_zero=True,
        directed=False,
        self_loops=False,
    )

    hist = []
    prev_abs = None
    per_round_logs = []

    for r in range(1, max_rounds + 1):
        total_delta, sweep_log = one_mdl_round(state, niter=niter, use_optional=use_optional)
        hist.append(total_delta)
        E = int(state.get_graph().num_edges())

        round_log = {"round": r, "total_delta": total_delta, "edges": E}
        round_log.update(sweep_log)
        per_round_logs.append(round_log)

        sweep_msg = ", ".join([f"{k}={v:.6g}" for k, v in sweep_log.items()])
        print(f"[{tag}] round={r:02d}  total_delta={total_delta:.6g}  E={E}  |  {sweep_msg}")

        if abs(total_delta) < tol:
            break
        if prev_abs is not None and abs(abs(total_delta) - prev_abs) < tol * 0.1:
            break
        prev_abs = abs(total_delta)

    return state, hist, per_round_logs


# ============================================================
# 主程序
# ============================================================

def main():
    np.random.seed(SEED)
    try:
        gt.seed_rng(SEED)
    except Exception:
        pass

    outdir = make_outdir(OUTDIR)
    X, meta = load_votes(NPZ_PATH)
    folds = load_shared_splits(SPLIT_PATH)
    N, M = X.shape
    names = meta.get("names", np.array([f"v{i}" for i in range(N)], dtype=object))

    print("=" * 96)
    print("[MDL+SBM robust revised] fivefold CV")
    print(f"[data] X.shape = {X.shape}")
    print(f"[splits] {SPLIT_PATH}")
    print(f"[primary score] {PRIMARY_SCORE}")
    print(f"[theta repair] enabled={REPAIR_NONFINITE_THETA}, mode={THETA_REPAIR_MODE}, clip={CLIP_REPAIRED_THETA}, clip_abs={THETA_CLIP_ABS}")
    print("=" * 96)

    # ---------------- CV ----------------
    cv_rows = []
    theta_diag_rows = []

    for k, (tr, te) in enumerate(folds, start=1):
        Xtr = X[:, tr]
        Xte = X[:, te]
        print("\n" + "-" * 96)
        print(f"[cv-mdl+sbm] fold={k}/{len(folds)} trainM={Xtr.shape[1]} testM={Xte.shape[1]}")

        state, hist, round_logs = fit_mdl_sbm(
            Xtr,
            tag=f"mdl+sbm-f{k}",
            max_rounds=CV_MAX_ROUNDS,
            niter=NITER_PER_ROUND,
            tol=TOL,
            use_optional=True,
        )

        g, xprop, W, theta, theta_meta = state_to_dense_checked(state, N)
        theta_diag = theta_diagnostics(theta, tag=f"cv_fold_{k}", theta_meta=theta_meta)
        theta_diag_rows.append(theta_diag)

        if theta_diag["theta_nonfinite_count"] > 0:
            print(
                f"[warn] fold {k}: theta had {theta_diag['theta_nonfinite_count']} non-finite values; "
                f"repaired={theta_diag['theta_repaired']} mode={theta_diag['theta_repair_mode']}"
            )

        scores = heldout_scores_zero_ising(Xte, W, theta)
        cv_rows.append({
            "fold": k,
            "heldout_loglik_total": float(scores["ll_total"]),
            "heldout_loglik_per_entry": float(scores["ll_per_entry"]),
            "heldout_loglik_per_vote": float(scores["ll_per_vote"]),
            "heldout_loglik_total_nonzero": float(scores["ll_total_nonzero"]),
            "heldout_loglik_per_entry_nonzero": float(scores["ll_per_entry_nonzero"]),
            "heldout_loglik_per_vote_nonzero": float(scores["ll_per_vote_nonzero"]),
            "heldout_n_entries": int(scores["n_entries"]),
            "heldout_n_nonzero": int(scores["n_nonzero"]),
            "heldout_frac_nonzero": float(scores["frac_nonzero"]),
            "edges": int(g.num_edges()),
            "last_total_delta": float(hist[-1]) if hist else np.nan,
            "theta_std": float(theta_diag["theta_std"]),
            "theta_all_zero": bool(theta_diag["theta_all_zero"]),
            "theta_nonfinite_count": int(theta_diag["theta_nonfinite_count"]),
            "theta_repaired": bool(theta_diag["theta_repaired"]),
            "theta_repair_mode": str(theta_diag["theta_repair_mode"]),
        })

    df_cv = pd.DataFrame(cv_rows).sort_values("fold").reset_index(drop=True)
    df_theta = pd.DataFrame(theta_diag_rows)

    cv_curve = pd.DataFrame([{
        "mean_ll_total": float(df_cv["heldout_loglik_total"].mean()),
        "std_ll_total": float(df_cv["heldout_loglik_total"].std(ddof=1)),
        "mean_ll_per_entry": float(df_cv["heldout_loglik_per_entry"].mean()),
        "std_ll_per_entry": float(df_cv["heldout_loglik_per_entry"].std(ddof=1)),
        "mean_ll_per_vote": float(df_cv["heldout_loglik_per_vote"].mean()),
        "std_ll_per_vote": float(df_cv["heldout_loglik_per_vote"].std(ddof=1)),
        "mean_ll_total_nonzero": float(df_cv["heldout_loglik_total_nonzero"].mean()),
        "std_ll_total_nonzero": float(df_cv["heldout_loglik_total_nonzero"].std(ddof=1)),
        "mean_ll_per_entry_nonzero": float(df_cv["heldout_loglik_per_entry_nonzero"].mean()),
        "std_ll_per_entry_nonzero": float(df_cv["heldout_loglik_per_entry_nonzero"].std(ddof=1)),
        "mean_ll_per_vote_nonzero": float(df_cv["heldout_loglik_per_vote_nonzero"].mean()),
        "std_ll_per_vote_nonzero": float(df_cv["heldout_loglik_per_vote_nonzero"].std(ddof=1)),
        "mean_frac_nonzero": float(df_cv["heldout_frac_nonzero"].mean()),
        "std_frac_nonzero": float(df_cv["heldout_frac_nonzero"].std(ddof=1)),
        "mean_edges": float(df_cv["edges"].mean()),
        "std_edges": float(df_cv["edges"].std(ddof=1)),
        "mean_theta_nonfinite_count": float(df_cv["theta_nonfinite_count"].mean()),
        "n_folds": int(len(df_cv)),
    }])

    # ---------------- full fit ----------------
    print("\n" + "=" * 96)
    print("[MDL+SBM robust revised] full-data fit")
    print("=" * 96)

    state, hist, round_logs = fit_mdl_sbm(
        X,
        tag="mdl+sbm-full",
        max_rounds=FULL_MAX_ROUNDS,
        niter=NITER_PER_ROUND,
        tol=TOL,
        use_optional=True,
    )

    g, xprop, W, theta, theta_meta = state_to_dense_checked(state, N)
    full_theta_diag = theta_diagnostics(theta, tag="full", theta_meta=theta_meta)
    theta_diag_rows.append(full_theta_diag)

    if full_theta_diag["theta_nonfinite_count"] > 0:
        print(
            f"[warn] full fit: theta had {full_theta_diag['theta_nonfinite_count']} non-finite values; "
            f"repaired={full_theta_diag['theta_repaired']} mode={full_theta_diag['theta_repair_mode']}"
        )

    blocks, base = get_blocks_from_state(state, N)
    pos_prop = gt.sfdp_layout(g, groups=base.get_blocks(), gamma=0.07)
    pos = extract_positions(pos_prop, N)

    df_edges = graph_to_edges(g, xprop, names=names)
    df_nodes = pd.DataFrame({
        "idx": np.arange(N),
        "name": names,
        "block": blocks,
        "theta": theta,
        "nonzero_votes": (X != 0).sum(axis=1),
    })

    cats, used_state_categories = get_edge_categories_from_state(state, df_edges=df_edges)

    n_neg_edges = int((df_edges["weight"] < 0).sum())
    n_pos_edges = int((df_edges["weight"] > 0).sum())
    n_zero_edges = int((df_edges["weight"] == 0).sum())

    # ---------------- save ----------------
    df_cv.to_csv(outdir / "mdl_sbm_cv_all_folds.csv", index=False)
    cv_curve.to_csv(outdir / "mdl_sbm_cv_curve.csv", index=False)
    df_edges.to_csv(outdir / "mdl_sbm_full_edges.csv", index=False)
    df_nodes.to_csv(outdir / "mdl_sbm_node_blocks.csv", index=False)
    cats.to_csv(outdir / "mdl_sbm_weight_categories.csv", index=False)
    pd.DataFrame(theta_diag_rows).to_csv(outdir / "mdl_sbm_theta_diagnostics.csv", index=False)
    pd.DataFrame(round_logs).to_csv(outdir / "mdl_sbm_full_round_logs.csv", index=False)
    np.save(outdir / "mdl_sbm_positions.npy", pos)
    np.save(outdir / "mdl_sbm_weights.npy", df_edges["weight"].to_numpy(dtype=float))

    summary = {
        "npz_path": NPZ_PATH,
        "split_path": SPLIT_PATH,
        "shape": [int(N), int(M)],
        "full_edges": int(g.num_edges()),
        "n_blocks": int(pd.Series(blocks).nunique()),
        "n_negative_edges": n_neg_edges,
        "n_positive_edges": n_pos_edges,
        "n_zero_edges": n_zero_edges,
        "weight_categories_from_state": bool(used_state_categories),
        "weight_category_values": cats["weight"].tolist(),
        "weight_category_counts": cats["count"].astype(int).tolist(),
        "primary_score": PRIMARY_SCORE,
        "cv_mean_ll_total": float(cv_curve["mean_ll_total"].iloc[0]),
        "cv_std_ll_total": float(cv_curve["std_ll_total"].iloc[0]),
        "cv_mean_ll_per_entry": float(cv_curve["mean_ll_per_entry"].iloc[0]),
        "cv_std_ll_per_entry": float(cv_curve["std_ll_per_entry"].iloc[0]),
        "cv_mean_ll_per_vote": float(cv_curve["mean_ll_per_vote"].iloc[0]),
        "cv_std_ll_per_vote": float(cv_curve["std_ll_per_vote"].iloc[0]),
        "cv_mean_ll_total_nonzero": float(cv_curve["mean_ll_total_nonzero"].iloc[0]),
        "cv_std_ll_total_nonzero": float(cv_curve["std_ll_total_nonzero"].iloc[0]),
        "cv_mean_ll_per_entry_nonzero": float(cv_curve["mean_ll_per_entry_nonzero"].iloc[0]),
        "cv_std_ll_per_entry_nonzero": float(cv_curve["std_ll_per_entry_nonzero"].iloc[0]),
        "cv_mean_ll_per_vote_nonzero": float(cv_curve["mean_ll_per_vote_nonzero"].iloc[0]),
        "cv_std_ll_per_vote_nonzero": float(cv_curve["std_ll_per_vote_nonzero"].iloc[0]),
        "cv_mean_frac_nonzero": float(cv_curve["mean_frac_nonzero"].iloc[0]),
        "cv_std_frac_nonzero": float(cv_curve["std_frac_nonzero"].iloc[0]),
        "cv_mean_edges": float(cv_curve["mean_edges"].iloc[0]),
        "cv_std_edges": float(cv_curve["std_edges"].iloc[0]),
        "cv_mean_theta_nonfinite_count": float(cv_curve["mean_theta_nonfinite_count"].iloc[0]),
        "full_fit_total_deltas": [float(x) for x in hist],
        "theta_full": full_theta_diag,
        "theta_repair_enabled": bool(REPAIR_NONFINITE_THETA),
        "theta_repair_mode": THETA_REPAIR_MODE,
        "theta_clip_abs": THETA_CLIP_ABS if CLIP_REPAIRED_THETA else None,
    }
    (outdir / "mdl_sbm_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # ---------------- report ----------------
    print("\n" + "=" * 96)
    print("[done] MDL+SBM robust revised finished")
    print(f"[save] {outdir}")
    print(f"[MDL+SBM] full edges = {int(g.num_edges())}")
    print(f"[MDL+SBM] negative edges = {n_neg_edges}")
    print(f"[MDL+SBM] categories(source={'state' if used_state_categories else 'edges'}) = {cats['weight'].tolist()}")
    print(f"[MDL+SBM] cv mean total(all) = {cv_curve['mean_ll_total'].iloc[0]:.6f}")
    print(f"[MDL+SBM] cv mean total(nonzero) = {cv_curve['mean_ll_total_nonzero'].iloc[0]:.6f}")
    print(f"[MDL+SBM] cv mean per-entry(all) = {cv_curve['mean_ll_per_entry'].iloc[0]:.6f}")
    print(f"[MDL+SBM] cv mean per-entry(nonzero) = {cv_curve['mean_ll_per_entry_nonzero'].iloc[0]:.6f}")
    print(f"[MDL+SBM] cv mean frac(nonzero) = {cv_curve['mean_frac_nonzero'].iloc[0]:.6f}")
    print(f"[MDL+SBM] theta std(full) = {full_theta_diag['theta_std']:.6g}")
    print(f"[MDL+SBM] theta all-zero(full) = {full_theta_diag['theta_all_zero']}")
    print(f"[MDL+SBM] theta nonfinite(full) = {full_theta_diag['theta_nonfinite_count']}")
    print(f"[MDL+SBM] theta repaired(full) = {full_theta_diag['theta_repaired']}")
    print("=" * 96)


if __name__ == "__main__":
    main()
