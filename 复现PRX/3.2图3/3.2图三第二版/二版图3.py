#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PRX 2025 Fig.3 巴西国会投票数据：快速预览版
------------------------------------------------
目标：
1. 先快速看到 Fig.3 的大致趋势，不追求完全贴论文最终数值
2. 默认使用 3-fold CV；也支持单次 holdout，更快
3. 输出：
   - summary_fast.json
   - l1_scores_fast.csv
   - fig3c_weight_distributions_fast.png
   - fig3d_cv_comparison_fast.png
   - fig3_cd_combined_fast.png
   - （可选）快速网络图

说明：
- 这是“快速预览版”，不是最终严格版
- 如果你先想看结果，这版比 5-fold + 多轮精调快很多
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
import matplotlib.pyplot as plt
import graph_tool.all as gt


# ============================================================
# 固定路径
# ============================================================

NPZ_PATH = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz"
OUTDIR = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/out_fig3_fast_preview"

# 运行模式：
# "3fold"   -> 3 折交叉验证（推荐）
# "holdout" -> 单次 80/20 划分（更快）
MODE = "3fold"

SEED = 1

# 快速模式参数
N_FOLDS = 3
HOLDOUT_FRAC = 0.2

# 比较粗的 lambda 网格：先看趋势
LAMBDA_GRID = [0.001, 0.01, 0.1, 0.5, 1]

# 降低优化轮数，加快速度
MAX_ROUNDS = 20
NITER_PER_ROUND = 6
TOL = 1e-4

# 是否尝试画网络图（会更慢）
DRAW_NETWORKS = True


# ============================================================
# 工具函数
# ============================================================
def safe_float(x, default=0.0):
    try:
        y = float(x)
        if np.isfinite(y):
            return y
        return default
    except Exception:
        return default

def make_outdir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_votes(npz_path: str):
    z = np.load(npz_path, allow_pickle=True)
    if "X" in z.files:
        X = z["X"].astype(np.int8)
    else:
        # 保险处理：如果键名不是 X，就取第一个 ndarray
        first_key = z.files[0]
        X = z[first_key].astype(np.int8)

    meta = {}
    for k in z.files:
        if k != "X":
            meta[k] = z[k]
    return X, meta


def prop_to_numpy(prop, n=None, g=None, default=0.0):
    """
    尽可能把 graph-tool property / scalar 转成长度为 n 的 1D numpy 数组。
    对某些版本里 get_theta() 返回 0 维标量的情况做兼容。
    """
    # fast path: .fa / .a
    for attr in ("fa", "a"):
        if hasattr(prop, attr):
            try:
                arr = np.asarray(getattr(prop, attr), dtype=float)

                # 正常情况：长度为 n 的一维数组
                if arr.ndim == 1 and (n is None or arr.size == n):
                    return arr.copy()

                # 有些奇怪情况：shape=(n,1)
                if arr.ndim == 2 and arr.shape[1] == 1 and (n is None or arr.shape[0] == n):
                    return arr[:, 0].copy()

                # 标量情况：广播成长度 n
                if arr.ndim == 0:
                    if n is None:
                        return np.asarray([float(arr)], dtype=float)
                    return np.full(n, float(arr), dtype=float)
            except Exception:
                pass

    # 再尝试按 vertex 逐个取值
    if g is not None and n is not None:
        try:
            vals = np.empty(n, dtype=float)
            for i, v in enumerate(g.vertices()):
                vals[i] = float(prop[v])
            return vals
        except Exception:
            pass

    # 最后兜底：把它当成标量
    try:
        val = float(prop)
        if n is None:
            return np.asarray([val], dtype=float)
        return np.full(n, val, dtype=float)
    except Exception:
        if n is None:
            return np.asarray([float(default)], dtype=float)
        return np.full(n, float(default), dtype=float)

def state_to_dense(state, n):
    """
    从 graph-tool 的重建状态中提取：
    - 图 g
    - 边权 property xprop
    - 稠密对称权重矩阵 W
    - 节点偏置 theta（保证返回长度 n 的 1D 数组）
    并把 nan/inf 全部清掉
    """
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

    theta = prop_to_numpy(tprop, n=n, g=g, default=0.0).astype(float)
    theta = np.asarray(theta, dtype=float).reshape(-1)

    if theta.size == 1:
        theta = np.full(n, float(theta[0]), dtype=float)
    elif theta.size != n:
        theta = np.zeros(n, dtype=float)

    # 清掉非有限值
    W = np.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
    theta = np.nan_to_num(theta, nan=0.0, posinf=0.0, neginf=0.0)

    return g, xprop, W, theta

def heldout_pseudologlik_zero_ising(Xtest, W, theta):
    """
    三态 zero-valued Ising 的伪似然近似：
        log P(x|W,theta) ~= sum_i [x_i h_i - log(1 + 2 cosh(h_i))]
    其中：
        h_i = sum_j W_ij x_j + theta_i
        x_i in {-1, 0, 1}

    做了数值保险：
    - 清理 W/theta 中的 nan/inf
    - 若 H 中仍出现非有限值，则返回 nan
    """
    W = np.asarray(W, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(-1)

    W = np.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
    theta = np.nan_to_num(theta, nan=0.0, posinf=0.0, neginf=0.0)

    if theta.size == 1:
        theta = np.full(W.shape[0], float(theta[0]), dtype=float)
    elif theta.size != W.shape[0]:
        raise ValueError(
            f"theta length mismatch: theta.size={theta.size}, W.shape[0]={W.shape[0]}"
        )

    H = W @ Xtest + theta[:, None]

    if not np.all(np.isfinite(H)):
        print("[warn] non-finite H detected in heldout likelihood")
        return np.nan

    # 稳定计算 log(1 + e^H + e^{-H}) = log(1 + 2 cosh(H))
    a = np.maximum.reduce([
        np.zeros_like(H),
        H,
        -H
    ])
    log_denom = a + np.log(
        np.exp(-a) + np.exp(H - a) + np.exp(-H - a)
    )

    ll_mat = Xtest * H - log_denom

    if not np.all(np.isfinite(ll_mat)):
        print("[warn] non-finite log-likelihood matrix detected")
        return np.nan

    ll = np.sum(ll_mat)
    return float(ll)


def greedy_fit_state(state, max_rounds=8, niter=6, tol=1e-5, tag="fit"):
    hist = []
    prev_abs = None

    for r in range(1, max_rounds + 1):
        ret = state.mcmc_sweep(beta=np.inf, niter=niter)
        delta = float(ret[0])
        hist.append(delta)

        try:
            E = int(state.get_graph().num_edges())
        except Exception:
            E = -1

        print(f"[{tag}] round={r:02d}  delta={delta:.6g}  E={E}")

        if abs(delta) < tol:
            break

        if prev_abs is not None and abs(abs(delta) - prev_abs) < tol * 0.1:
            break

        prev_abs = abs(delta)

    return hist


def fit_mdl_sbm(X, tag="mdl+sbm"):
    state = gt.PseudoIsingBlockState(
        X,
        has_zero=True,
        directed=False,
        self_loops=False,
    )
    hist = greedy_fit_state(
        state,
        max_rounds=MAX_ROUNDS,
        niter=NITER_PER_ROUND,
        tol=TOL,
        tag=tag,
    )
    return state, hist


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

    hist = greedy_fit_state(
        state,
        max_rounds=MAX_ROUNDS,
        niter=NITER_PER_ROUND,
        tol=TOL,
        tag=tag,
    )
    return state, hist


def fit_l1(X, lam, tag="l1"):
    state = gt.PseudoIsingBlockState(
        X,
        has_zero=True,
        disable_xdist=True,
        disable_tdist=True,
        directed=False,
        self_loops=False,
    )
    state.update_entropy_args(xl1=float(lam))
    hist = greedy_fit_state(
        state,
        max_rounds=MAX_ROUNDS,
        niter=NITER_PER_ROUND,
        tol=TOL,
        tag=f"{tag}-lam{lam}",
    )
    return state, hist


def make_3folds(m, n_folds=3, seed=1):
    rng = np.random.default_rng(seed)
    idx = np.arange(m)
    rng.shuffle(idx)
    folds = np.array_split(idx, n_folds)

    out = []
    for k in range(n_folds):
        test_idx = np.sort(folds[k])
        train_idx = np.sort(np.setdiff1d(idx, test_idx, assume_unique=False))
        out.append((train_idx, test_idx))
    return out


def make_holdout(m, frac=0.2, seed=1):
    rng = np.random.default_rng(seed)
    idx = np.arange(m)
    rng.shuffle(idx)
    n_test = int(round(m * frac))
    test_idx = np.sort(idx[:n_test])
    train_idx = np.sort(idx[n_test:])
    return [(train_idx, test_idx)]


def evaluate_model_on_splits(X, splits, fit_kind, lam=None):
    n, _ = X.shape
    scores = []
    edges = []

    for k, (train_idx, test_idx) in enumerate(splits, start=1):
        Xtr = X[:, train_idx]
        Xte = X[:, test_idx]

        print(f"[eval-{fit_kind}] split {k}/{len(splits)}  trainM={Xtr.shape[1]}  testM={Xte.shape[1]}")

        if fit_kind == "mdl_sbm":
            state, _ = fit_mdl_sbm(Xtr, tag=f"mdl+sbm-s{k}")
        elif fit_kind == "mdl":
            state, _ = fit_mdl_no_sbm(Xtr, tag=f"mdl-s{k}")
        elif fit_kind == "l1":
            state, _ = fit_l1(Xtr, lam=lam, tag=f"l1-s{k}")
        else:
            raise ValueError("Unknown fit_kind")

        g, xprop, W, theta = state_to_dense(state, n)
        ll = heldout_pseudologlik_zero_ising(Xte, W, theta)
        E = int(g.num_edges())

        print(f"[eval-{fit_kind}] split={k}  ll={ll:.6f}  E={E}")

        scores.append(ll)
        edges.append(E)

    return float(np.mean(scores)), float(np.std(scores)), float(np.mean(edges))


def quick_draw_network(state, out_pdf, use_blocks=True):
    try:
        g = state.get_graph()
        xprop = state.get_x()

        if use_blocks:
            bstate = state.get_block_state()
            if hasattr(bstate, "levels"):
                base = bstate.levels[0]
                groups = base.get_blocks()
            else:
                base = bstate
                groups = base.get_blocks()

            pos = gt.sfdp_layout(g, groups=groups, gamma=0.08)
            ew = gt.prop_to_size(xprop.t(abs), mi=0.15, ma=3.2, power=1)
            base.draw(
                pos=pos,
                edge_pen_width=ew,
                edge_color=xprop,
                edge_gradient=[],
                output=str(out_pdf),
            )
        else:
            pos = gt.sfdp_layout(g, gamma=0.08)
            ew = gt.prop_to_size(xprop.t(abs), mi=0.15, ma=3.2, power=1)
            gt.graph_draw(
                g,
                pos=pos,
                edge_pen_width=ew,
                edge_color=xprop,
                output=str(out_pdf),
            )
        return True
    except Exception as e:
        print(f"[warn] quick_draw_network failed: {e}")
        return False


# ============================================================
# 主程序
# ============================================================

def main():
    np.random.seed(SEED)
    outdir = make_outdir(OUTDIR)

    X, meta = load_votes(NPZ_PATH)
    N, M = X.shape

    names = meta.get("names", np.array([f"v{i}" for i in range(N)], dtype=object))

    print("=" * 90)
    print("[data] quick preview mode")
    print(f"[data] NPZ_PATH = {NPZ_PATH}")
    print(f"[data] OUTDIR   = {OUTDIR}")
    print(f"[data] MODE     = {MODE}")
    print(f"[data] X.shape  = {X.shape}")
    print(f"[data] unique   = {np.unique(X)}")
    print("=" * 90)

    if MODE == "3fold":
        splits = make_3folds(M, n_folds=N_FOLDS, seed=SEED)
    elif MODE == "holdout":
        splits = make_holdout(M, frac=HOLDOUT_FRAC, seed=SEED)
    else:
        raise ValueError("MODE must be '3fold' or 'holdout'")

    # --------------------------------------------------------
    # 1) 全数据快速拟合 MDL + SBM / MDL
    # --------------------------------------------------------
    print("\n" + "=" * 90)
    print("[fit] full-data MDL + SBM")
    mdl_sbm_state, mdl_sbm_hist = fit_mdl_sbm(X, tag="full-mdl+sbm")
    mdl_sbm_g, mdl_sbm_x, mdl_sbm_W, mdl_sbm_theta = state_to_dense(mdl_sbm_state, N)
    mdl_sbm_edges = int(mdl_sbm_g.num_edges())

    print("\n" + "=" * 90)
    print("[fit] full-data MDL without SBM")
    mdl_state, mdl_hist = fit_mdl_no_sbm(X, tag="full-mdl")
    mdl_g, mdl_x, mdl_W, mdl_theta = state_to_dense(mdl_state, N)
    mdl_edges = int(mdl_g.num_edges())

    # --------------------------------------------------------
    # 2) L1 的快速模型选择
    # --------------------------------------------------------
    print("\n" + "=" * 90)
    print("[cv] quick L1 model selection")

    rows = []
    best_lambda = None
    best_score = -np.inf

    for lam in LAMBDA_GRID:
        print("\n" + "-" * 90)
        print(f"[cv] lambda = {lam}")

        mean_ll, std_ll, mean_E = evaluate_model_on_splits(X, splits, fit_kind="l1", lam=lam)
        rows.append({
            "lambda": float(lam),
            "mean_heldout_loglik": mean_ll,
            "std_heldout_loglik": std_ll,
            "mean_edges": mean_E,
        })

        print(f"[cv] lambda={lam}  mean_ll={mean_ll:.6f}  std_ll={std_ll:.6f}  mean_E={mean_E:.2f}")

        if np.isfinite(mean_ll) and mean_ll > best_score:
            best_score = mean_ll
            best_lambda = lam

    l1_scores = pd.DataFrame(rows).sort_values("lambda").reset_index(drop=True)

    # 如果全是 nan，给一个 fallback
    if best_lambda is None:
        print("[warn] all L1 held-out scores are NaN; fallback to smallest lambda")
        best_lambda = float(l1_scores["lambda"].min())

        # 对应 fallback 分数
        row0 = l1_scores.loc[l1_scores["lambda"] == best_lambda].iloc[0]
        best_score = row0["mean_heldout_loglik"]

    print("\n" + "=" * 90)
    print("[cv] best lambda =", best_lambda)

    # --------------------------------------------------------
    # 3) 最佳 lambda 在全数据上 refit
    # --------------------------------------------------------
    print("\n" + "=" * 90)
    print(f"[fit] full-data L1 refit with lambda={best_lambda}")
    l1_state, l1_hist = fit_l1(X, lam=best_lambda, tag="full-l1")
    l1_g, l1_x, l1_W, l1_theta = state_to_dense(l1_state, N)
    l1_edges = int(l1_g.num_edges())

    # --------------------------------------------------------
    # 4) 在同样 splits 上快速评估 MDL / MDL+SBM
    # --------------------------------------------------------
    print("\n" + "=" * 90)
    print("[eval] MDL / MDL+SBM on same splits")
    mdl_mean_ll, mdl_std_ll, mdl_mean_E = evaluate_model_on_splits(X, splits, fit_kind="mdl")
    mdl_sbm_mean_ll, mdl_sbm_std_ll, mdl_sbm_mean_E = evaluate_model_on_splits(X, splits, fit_kind="mdl_sbm")

    # --------------------------------------------------------
    # 5) 保存结果
    # --------------------------------------------------------
    mdl_weights = np.array([float(mdl_sbm_x[e]) for e in mdl_sbm_g.edges()], dtype=float)
    l1_weights = np.array([float(l1_x[e]) for e in l1_g.edges()], dtype=float)

    summary = {
        "mode": MODE,
        "npz_path": NPZ_PATH,
        "shape": [int(N), int(M)],
        "value_counts": {str(v): int(c) for v, c in zip(*np.unique(X, return_counts=True))},
        "quick_params": {
            "lambda_grid": LAMBDA_GRID,
            "max_rounds": MAX_ROUNDS,
            "niter_per_round": NITER_PER_ROUND,
            "n_folds": N_FOLDS if MODE == "3fold" else None,
            "holdout_frac": HOLDOUT_FRAC if MODE == "holdout" else None,
        },
        "mdl_sbm_full": {
            "edges": mdl_sbm_edges,
            "fit_deltas": [float(x) for x in mdl_sbm_hist],
        },
        "mdl_full": {
            "edges": mdl_edges,
            "fit_deltas": [float(x) for x in mdl_hist],
        },
        "l1_full": {
            "best_lambda": float(best_lambda),
            "edges": l1_edges,
            "fit_deltas": [float(x) for x in l1_hist],
        },
        "heldout_comparison": {
            "l1": {
                "mean_ll": float(best_score),
                "std_ll": float(l1_scores.loc[l1_scores["lambda"] == best_lambda, "std_heldout_loglik"].iloc[0]),
            },
            "mdl": {
                "mean_ll": float(mdl_mean_ll),
                "std_ll": float(mdl_std_ll),
            },
            "mdl_sbm": {
                "mean_ll": float(mdl_sbm_mean_ll),
                "std_ll": float(mdl_sbm_std_ll),
            }
        },
        "paper_targets": {
            "mdl_edges_approx": 1540,
            "l1_edges_approx": 10911,
        }
    }

    with open(outdir / "summary_fast.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    l1_scores.to_csv(outdir / "l1_scores_fast.csv", index=False)

    # --------------------------------------------------------
    # 6) 画图：panel c / d 快速版
    # --------------------------------------------------------
    plt.figure(figsize=(7.4, 4.2))
    bins = 60
    if len(l1_weights) > 0:
        plt.hist(l1_weights, bins=bins, density=True, alpha=0.50, label="L1")
    if len(mdl_weights) > 0:
        plt.hist(mdl_weights, bins=bins, density=True, alpha=0.50, label="MDL + SBM")
    plt.yscale("log")
    plt.xlabel("Inferred edge weight")
    plt.ylabel("Probability density")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outdir / "fig3c_weight_distributions_fast.png", dpi=180)
    plt.close()

    labels = ["L1", "MDL", "MDL+SBM"]
    means = [best_score, mdl_mean_ll, mdl_sbm_mean_ll]
    stds = [
        float(l1_scores.loc[l1_scores["lambda"] == best_lambda, "std_heldout_loglik"].iloc[0]),
        mdl_std_ll,
        mdl_sbm_std_ll,
    ]

    plt.figure(figsize=(5.8, 4.2))
    plt.errorbar(range(3), means, yerr=stds, fmt="o", capsize=4)
    plt.xticks(range(3), labels, rotation=15)
    plt.ylabel("Held-out log-likelihood")
    plt.tight_layout()
    plt.savefig(outdir / "fig3d_cv_comparison_fast.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    if len(l1_weights) > 0:
        axes[0].hist(l1_weights, bins=60, density=True, alpha=0.50, label="L1")
    if len(mdl_weights) > 0:
        axes[0].hist(mdl_weights, bins=60, density=True, alpha=0.50, label="MDL + SBM")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Inferred edge weight")
    axes[0].set_ylabel("Probability density")
    axes[0].legend(frameon=False)
    axes[0].set_title("(c) Quick weight distributions")

    axes[1].errorbar(range(3), means, yerr=stds, fmt="o", capsize=4)
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(labels, rotation=15)
    axes[1].set_ylabel("Held-out log-likelihood")
    axes[1].set_title("(d) Quick comparison")

    fig.tight_layout()
    fig.savefig(outdir / "fig3_cd_combined_fast.png", dpi=180)
    plt.close(fig)

    # --------------------------------------------------------
    # 7) 可选：快速网络图
    # --------------------------------------------------------
    if DRAW_NETWORKS:
        print("\n" + "=" * 90)
        print("[draw] quick network drawings")
        quick_draw_network(mdl_sbm_state, outdir / "fig3a_mdl_sbm_fast.pdf", use_blocks=True)
        quick_draw_network(l1_state, outdir / "fig3b_l1_fast.pdf", use_blocks=False)

    # --------------------------------------------------------
    # 8) 文本报告
    # --------------------------------------------------------
    report = f"""
Quick preview finished
======================

MODE: {MODE}
NPZ:  {NPZ_PATH}
OUT:  {OUTDIR}

Data:
  N = {N}
  M = {M}
  unique values = {np.unique(X)}

Full-data fits:
  MDL + SBM edges = {mdl_sbm_edges}
  MDL without SBM edges = {mdl_edges}
  L1 best lambda = {best_lambda}
  L1 full-data edges = {l1_edges}

Held-out comparison:
  L1       mean = {best_score:.6f}
  MDL      mean = {mdl_mean_ll:.6f}
  MDL+SBM  mean = {mdl_sbm_mean_ll:.6f}

Saved:
  - summary_fast.json
  - l1_scores_fast.csv
  - fig3c_weight_distributions_fast.png
  - fig3d_cv_comparison_fast.png
  - fig3_cd_combined_fast.png
"""

    print("\n" + "=" * 90)
    print(report)
    print("=" * 90)

    with open(outdir / "README_fast.txt", "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()