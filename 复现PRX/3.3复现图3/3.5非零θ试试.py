#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
全数据复现 PRX 2025 Fig.3 的 MDL + SBM（paper-like 调试版）
=========================================================
目标：
1. 只在 full data (N=623, M=619) 上拟合；
2. 尽量保留论文模型的关键自由度：W + theta + SBM；
3. 避免之前脚本里 theta 被锁死为 0 的问题；
4. 详细打印/保存 entropy, E, B, theta, xvals, tvals 等诊断，便于判断是否接近论文结果。

和你之前 v5/v6 的本质差别：
- 不再把 tvals=0 固定死。否则在 q_t=1 且 theta 初值为 0 时，theta 的唯一类别值永远不会离开 0；
- 不再把 xvals=0 固定死。否则权重类别值也被锁住；
- 仍然保留有界范围和 bisect 边界，尽量避免 graph-tool 2.98 数值炸裂；
- 采用分阶段 schedule：
    阶段 A：先学习边 + SBM + xvals（theta 关）
    阶段 B：打开 theta + tvals（但先不打开 theta_multiflip）
    阶段 C：若 theta 已经稳定非零，再低概率打开 theta_multiflip；
- 最终按最小 entropy 选 state，而不是最后一轮。

输出：
OUT_DIR/
  mdl_sbm_full_rounds.csv
  mdl_sbm_full_edges.csv
  mdl_sbm_full_nodes.csv
  mdl_sbm_weight_categories.csv
  mdl_sbm_summary.json
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import inspect
from pathlib import Path
import numpy as np
import pandas as pd
import graph_tool.all as gt

# =========================
# 路径
# =========================
NPZ_PATH = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz"
OUT_DIR = Path("out_fig3_full/mdl_sbm_full_paperlike")
SEED = 1

# =========================
# 关键参数（尽量接近 paper，但优先保证可运行）
# =========================
# 分阶段： (名称, rounds, beta, options)
STAGES = [
    # 先把图结构 + SBM + x 类别值学出来，避免一开始 theta 乱飞
    dict(name="A_edge_sbm", rounds=8, beta=1.0,
         edge=1.0, edge_swap=1.0, sbm=1.0,
         edge_multiflip=0.0,
         xvals=1.0, theta=0.0, tvals=0.0, theta_multiflip=0.0),
    # 再打开 theta 和 tvals，让唯一的 theta 类别值能真正离开 0
    dict(name="B_enable_theta", rounds=10, beta=2.0,
         edge=1.0, edge_swap=1.0, sbm=1.0,
         edge_multiflip=0.0,
         xvals=1.0, theta=1.0, tvals=1.0, theta_multiflip=0.0),
    # 再加强最小化力度；仍然先不打开 theta_multiflip
    dict(name="C_shrink_dl", rounds=12, beta=5.0,
         edge=1.0, edge_swap=1.0, sbm=1.0,
         edge_multiflip=0.0,
         xvals=1.0, theta=1.0, tvals=1.0, theta_multiflip=0.0),
    # 最后一阶段才谨慎打开 theta_multiflip，让 theta categories 有机会分裂，但概率很小
    dict(name="D_theta_multiflip", rounds=12, beta=np.inf,
         edge=1.0, edge_swap=1.0, sbm=1.0,
         edge_multiflip=0.0,
         xvals=1.0, theta=1.0, tvals=1.0, theta_multiflip=0.15),
]

NITER_PER_ROUND = 8
ENT_EPS_ABS = 1e-2
PATIENCE = 12

# 为了避免数值问题设置的硬边界
X_RANGE = (-2.0, 2.0)
# q_t=1 起步；后续若 theta_multiflip 生效，graph-tool 会自己处理类别
THETA_RANGE = [(-5.0, 5.0)]
XDELTA_INIT = 1e-2
TDELTA_INIT = [1e-2]

EDGE_BISECT = dict(
    min_bound=-2.0, max_bound=2.0,
    min_init=-0.5, max_init=0.5,
    maxiter=60, tol=2e-3, ftol=100.0,
    nmax_extend=4, reversible=True,
)
THETA_BISECT = dict(
    min_bound=-5.0, max_bound=5.0,
    min_init=-1.0, max_init=1.0,
    maxiter=60, tol=2e-3, ftol=100.0,
    nmax_extend=4, reversible=True,
)
THETA_BISECT_ARGS = [THETA_BISECT]


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return float(default)


def _filter_kwargs_for_callable(fn, kwargs: dict) -> dict:
    try:
        sig = inspect.signature(fn)
        allowed = set(sig.parameters.keys())
        return {k: v for k, v in kwargs.items() if k in allowed}
    except Exception:
        return dict(kwargs)


def load_npz_matrix(npz_path: str):
    z = np.load(npz_path, allow_pickle=True)
    if "X" in z.files:
        X = z["X"]
    else:
        X = z[z.files[0]]
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape={X.shape}")
    return X


def prop_to_numpy_checked(p, n=None, name="prop", allow_scalar_broadcast=False):
    if p is None:
        if allow_scalar_broadcast and n is not None:
            return np.zeros(int(n), dtype=float), True
        raise ValueError(f"{name} is None and broadcast not allowed.")

    if hasattr(p, "a"):
        arr = np.asarray(p.a)
    else:
        arr = np.asarray(p)

    scalar_broadcast = False
    if arr.ndim == 0:
        val = arr.item()
        if val is None:
            if allow_scalar_broadcast and n is not None:
                return np.zeros(int(n), dtype=float), True
            raise ValueError(f"{name} scalar None not allowed.")
        if allow_scalar_broadcast and n is not None:
            arr = np.full(int(n), float(val), dtype=float)
            scalar_broadcast = True
        else:
            arr = np.asarray([float(val)], dtype=float)

    if arr.ndim == 1 and arr.shape[0] == 1 and allow_scalar_broadcast and n is not None:
        v0 = arr[0]
        if v0 is None:
            arr = np.zeros(int(n), dtype=float)
        else:
            arr = np.full(int(n), float(v0), dtype=float)
        scalar_broadcast = True

    if n is not None and arr.ndim >= 1 and arr.shape[0] != int(n):
        raise ValueError(f"{name} length mismatch: {arr.shape[0]} vs {n}")
    return arr.astype(float, copy=False), scalar_broadcast


def try_copy_state(state):
    try:
        return state.copy()
    except Exception:
        return None


def get_params_safe(state):
    params = {}
    try:
        ret = state.get_params(params)
        if isinstance(ret, dict) and not params:
            params = ret
    except Exception:
        params = {}
    return params if isinstance(params, dict) else {}


def extract_theta(state, n: int):
    if not hasattr(state, "get_theta"):
        raise AttributeError("state has no get_theta()")
    theta_src = "get_theta"
    th = state.get_theta()

    if th is None:
        theta_src = "get_theta_none"
        params = get_params_safe(state)
        base = params.get("theta", None)
        if base is None:
            arr = np.zeros(int(n), dtype=float)
            scalar_b = True
            theta_src = "get_theta_none->zeros"
        else:
            base = np.asarray(base)
            if base.ndim == 0:
                v = base.item()
                v = 0.0 if v is None else float(v)
                arr = np.full(int(n), v, dtype=float)
                scalar_b = True
                theta_src = "get_theta_none->params_scalar"
            else:
                base = base.astype(float).ravel()
                if base.size == 1:
                    arr = np.full(int(n), float(base[0]), dtype=float)
                    scalar_b = True
                    theta_src = "get_theta_none->params_len1"
                elif base.size == int(n):
                    arr = base.copy()
                    scalar_b = False
                    theta_src = "get_theta_none->params_lenN"
                else:
                    arr = np.zeros(int(n), dtype=float)
                    scalar_b = True
                    theta_src = f"get_theta_none->params_unexpected_{base.size}"
    else:
        arr, scalar_b = prop_to_numpy_checked(th, n=n, name="theta", allow_scalar_broadcast=True)
        if arr.dtype == object:
            try:
                arr = np.asarray([float(v[0]) if hasattr(v, "__len__") and len(v) > 0 else float(v)
                                  for v in arr], dtype=float)
            except Exception:
                arr = np.zeros(int(n), dtype=float)
                scalar_b = True
                theta_src = "get_theta_object->zeros"

    arr = np.asarray(arr, dtype=float).reshape(-1)
    if arr.size != int(n):
        raise ValueError(f"theta length mismatch after extraction: {arr.size} vs {n}")

    nonfinite = int(np.sum(~np.isfinite(arr)))
    meta = {
        "theta_min": safe_float(np.nanmin(arr), default=np.nan),
        "theta_max": safe_float(np.nanmax(arr), default=np.nan),
        "theta_mean": safe_float(np.nanmean(arr), default=np.nan),
        "theta_std": safe_float(np.nanstd(arr), default=np.nan),
        "theta_all_zero": bool(np.all(arr == 0)) if nonfinite == 0 else False,
        "theta_scalar_broadcast": bool(scalar_b),
        "theta_source": str(theta_src),
    }
    return arr, meta, nonfinite


def get_xvals_safe(state):
    try:
        return np.asarray(state.get_xvals(), dtype=float).ravel()
    except Exception:
        return None


def get_tvals_safe(state):
    try:
        return np.asarray(state.get_tvals(), dtype=float).ravel()
    except Exception:
        return None


def get_block_count_safe(state):
    try:
        bs = state.get_block_state()
        if hasattr(bs, "levels"):
            base = bs.levels[0]
        else:
            base = bs
        blocks = base.get_blocks()
        b, _ = prop_to_numpy_checked(blocks, n=state.get_graph().num_vertices(), name="blocks", allow_scalar_broadcast=False)
        b = b.astype(int)
        return int(pd.Series(b).nunique()), b
    except Exception:
        return None, None


def build_state(X: np.ndarray):
    state = gt.PseudoIsingBlockState(
        X,
        has_zero=True,
        directed=False,
        self_loops=False,
        x_range=X_RANGE,
        theta_range=THETA_RANGE,
        xdelta=XDELTA_INIT,
        tdelta=TDELTA_INIT,
        x=0.0,
        theta=[0.0],
    )
    return state


def one_round(state, stage: dict, r: int):
    edge_args = {"bisect_args": EDGE_BISECT, "pxu": 0.5}
    if hasattr(state, "edge_mcmc_sweep"):
        edge_args = _filter_kwargs_for_callable(getattr(state, "edge_mcmc_sweep"), edge_args)

    theta_args = {"beta": stage["beta"], "niter": 1, "ptu": 0.5, "bisect_args": THETA_BISECT_ARGS}
    if hasattr(state, "theta_mcmc_sweep"):
        theta_args = _filter_kwargs_for_callable(getattr(state, "theta_mcmc_sweep"), theta_args)

    xvals_args = {"beta": stage["beta"], "niter": 50, "bisect_args": EDGE_BISECT}
    if hasattr(state, "xvals_sweep"):
        xvals_args = _filter_kwargs_for_callable(getattr(state, "xvals_sweep"), xvals_args)

    tvals_args = {"beta": stage["beta"], "niter": 50, "bisect_args": THETA_BISECT}
    if hasattr(state, "tvals_sweep"):
        tvals_args = _filter_kwargs_for_callable(getattr(state, "tvals_sweep"), tvals_args)

    theta_multiflip_args = {"beta": stage["beta"], "niter": 1}
    if hasattr(state, "theta_multiflip_mcmc_sweep"):
        theta_multiflip_args = _filter_kwargs_for_callable(getattr(state, "theta_multiflip_mcmc_sweep"), theta_multiflip_args)

    main_kwargs = dict(
        beta=stage["beta"],
        niter=NITER_PER_ROUND,
        edge=stage["edge"],
        edge_swap=stage["edge_swap"],
        sbm=stage["sbm"],
        edge_multiflip=stage["edge_multiflip"],
        xvals=stage["xvals"],
        theta=stage["theta"],
        theta_multiflip=stage["theta_multiflip"],
        tvals=stage["tvals"],
        edge_mcmc_args=edge_args,
        theta_mcmc_args=theta_args,
        xvals_mcmc_args=xvals_args,
        tvals_mcmc_args=tvals_args,
        theta_multiflip_mcmc_args=theta_multiflip_args,
        verbose=False,
    )

    fn = getattr(state, "mcmc_sweep")
    main_kwargs = _filter_kwargs_for_callable(fn, main_kwargs)

    S_before = safe_float(state.entropy(), default=np.nan)
    ret = fn(**main_kwargs)
    dS = safe_float(ret[0] if isinstance(ret, (tuple, list)) and len(ret) > 0 else ret, default=np.nan)
    S_after = safe_float(state.entropy(), default=np.nan)

    g = state.get_graph()
    E = int(g.num_edges())
    n = g.num_vertices()
    theta, theta_meta, nonfinite = extract_theta(state, n)
    xvals = get_xvals_safe(state)
    tvals = get_tvals_safe(state)
    B, _ = get_block_count_safe(state)
    params = get_params_safe(state)

    row = {
        "global_round": r + 1,
        "stage": stage["name"],
        "beta": float(stage["beta"]) if stage["beta"] != np.inf else float("inf"),
        "dS": dS,
        "S_before": S_before,
        "S_after": S_after,
        "E": E,
        "B": B,
        "xdelta": safe_float(params.get("xdelta", np.nan), default=np.nan),
        "tdelta": safe_float(params.get("tdelta", [np.nan])[0] if isinstance(params.get("tdelta", None), (list, tuple, np.ndarray)) else params.get("tdelta", np.nan), default=np.nan),
        **theta_meta,
        "theta_nonfinite_count": nonfinite,
        "xK": None if xvals is None else int(xvals.size),
        "x_min": None if xvals is None else safe_float(np.min(xvals), default=np.nan),
        "x_max": None if xvals is None else safe_float(np.max(xvals), default=np.nan),
        "tK": None if tvals is None else int(tvals.size),
        "t_min": None if tvals is None else safe_float(np.min(tvals), default=np.nan),
        "t_max": None if tvals is None else safe_float(np.max(tvals), default=np.nan),
    }

    if nonfinite > 0:
        raise RuntimeError(f"theta became non-finite at round {r+1}: {theta_meta}")

    return state, row


def fit_full(X: np.ndarray):
    state = build_state(X)
    best_state = try_copy_state(state)
    best_S = safe_float(state.entropy(), default=np.inf)
    no_improve = 0
    rows = []
    global_r = 0

    print("=" * 96)
    print("[full-fit] start MDL+SBM full-data fit")
    print(f"[config] stages = {STAGES}")
    print(f"[config] X_RANGE={X_RANGE}, THETA_RANGE={THETA_RANGE}")
    print(f"[config] EDGE_BISECT={EDGE_BISECT}")
    print(f"[config] THETA_BISECT={THETA_BISECT}")
    print("=" * 96)

    for stage in STAGES:
        print("\n" + "-" * 96)
        print(f"[stage] {stage['name']}  rounds={stage['rounds']}  beta={stage['beta']}")
        print("-" * 96)
        for _ in range(stage["rounds"]):
            state, row = one_round(state, stage, global_r)
            rows.append(row)
            print(
                f"[r={row['global_round']:02d}] stage={row['stage']} beta={row['beta']}  "
                f"dS={row['dS']:.3g}  S={row['S_after']:.3g}  "
                f"E={row['E']}  B={row['B']}  "
                f"theta_std={row['theta_std']:.3g}  theta[min,max]=({row['theta_min']:.3g},{row['theta_max']:.3g})  "
                f"theta_src={row['theta_source']}  "
                f"xK={row['xK']} x[min,max]=({row['x_min']},{row['x_max']})  "
                f"tK={row['tK']} t[min,max]=({row['t_min']},{row['t_max']})"
            )

            S = row["S_after"]
            if np.isfinite(S) and S < best_S - ENT_EPS_ABS:
                bs = try_copy_state(state)
                if bs is not None:
                    best_state = bs
                best_S = S
                no_improve = 0
            else:
                no_improve += 1

            global_r += 1
            if no_improve >= PATIENCE:
                print(f"[stop] no entropy improvement >= {ENT_EPS_ABS} for {PATIENCE} rounds; best_S={best_S:.6g}")
                return best_state if best_state is not None else state, pd.DataFrame(rows)

    return best_state if best_state is not None else state, pd.DataFrame(rows)


def extract_final_outputs(state, X: np.ndarray):
    N = X.shape[0]
    g = state.get_graph()
    xprop = state.get_x()
    xvals = get_xvals_safe(state)
    theta, theta_meta, _ = extract_theta(state, N)
    B, blocks = get_block_count_safe(state)

    edges = []
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        if xvals is not None:
            idx = int(xprop[e])
            w = float(xvals[idx])
        else:
            w = safe_float(xprop[e], default=np.nan)
        edges.append((u, v, w))
    df_edges = pd.DataFrame(edges, columns=["u", "v", "weight"])

    if blocks is None:
        blocks = np.full(N, -1, dtype=int)
    df_nodes = pd.DataFrame({
        "node": np.arange(N, dtype=int),
        "block": blocks,
        "theta": theta,
        "nonzero_votes": (X != 0).sum(axis=1),
    })

    if xvals is None:
        cats = pd.DataFrame(columns=["weight", "count"])
    else:
        try:
            xhist = np.asarray(state.get_xhist(), dtype=int).ravel()
            counts = xhist[:len(xvals)] if len(xhist) >= len(xvals) else np.pad(xhist, (0, len(xvals)-len(xhist)))
        except Exception:
            uniq, cnt = np.unique(df_edges["weight"].to_numpy(dtype=float), return_counts=True)
            cats = pd.DataFrame({"weight": uniq, "count": cnt})
        else:
            cats = pd.DataFrame({"weight": xvals, "count": counts})
        cats = cats.sort_values("weight").reset_index(drop=True)

    summary = {
        "shape": [int(X.shape[0]), int(X.shape[1])],
        "full_edges": int(g.num_edges()),
        "n_blocks": int(B) if B is not None else None,
        "theta_std": float(np.std(theta)),
        "theta_min": float(np.min(theta)),
        "theta_max": float(np.max(theta)),
        "theta_all_zero": bool(np.allclose(theta, 0.0)),
        "positive_edges": int((df_edges["weight"] > 0).sum()) if len(df_edges) else 0,
        "negative_edges": int((df_edges["weight"] < 0).sum()) if len(df_edges) else 0,
        "weight_categories": [] if cats.empty else cats["weight"].astype(float).tolist(),
        "weight_counts": [] if cats.empty else cats["count"].astype(int).tolist(),
    }
    return df_edges, df_nodes, cats, summary


def main():
    ensure_dir(OUT_DIR)
    np.random.seed(SEED)
    try:
        gt.seed_rng(SEED)
    except Exception:
        pass

    X = load_npz_matrix(NPZ_PATH).astype(np.int8)
    print(f"[data] path={NPZ_PATH}")
    print(f"[data] X.shape={X.shape}, unique={np.unique(X)}")

    state_best, df_rounds = fit_full(X.astype(float))
    df_rounds.to_csv(OUT_DIR / "mdl_sbm_full_rounds.csv", index=False)

    df_edges, df_nodes, cats, summary = extract_final_outputs(state_best, X)
    df_edges.to_csv(OUT_DIR / "mdl_sbm_full_edges.csv", index=False)
    df_nodes.to_csv(OUT_DIR / "mdl_sbm_full_nodes.csv", index=False)
    cats.to_csv(OUT_DIR / "mdl_sbm_weight_categories.csv", index=False)
    (OUT_DIR / "mdl_sbm_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 96)
    print("[done] full-data MDL+SBM fit finished")
    print(f"[save] {OUT_DIR}")
    print(f"[summary] full_edges={summary['full_edges']}")
    print(f"[summary] n_blocks={summary['n_blocks']}")
    print(f"[summary] theta_std={summary['theta_std']:.6g}, theta_range=({summary['theta_min']:.6g}, {summary['theta_max']:.6g})")
    print(f"[summary] theta_all_zero={summary['theta_all_zero']}")
    print(f"[summary] positive_edges={summary['positive_edges']}, negative_edges={summary['negative_edges']}")
    print(f"[summary] weight_categories={summary['weight_categories']}")
    print("=" * 96)


if __name__ == "__main__":
    main()
