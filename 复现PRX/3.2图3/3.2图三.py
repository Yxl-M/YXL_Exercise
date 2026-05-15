#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
严格按 PRX 2025 Fig.3 理论口径复现巴西国会投票实验（PyCharm 直接运行版）

理论口径（来自论文与 graph-tool 官方文档）：
1) 数据：N=623, M=619，投票状态 x_i ∈ {-1,0,1}
2) 模型：zero-valued equilibrium Ising + pseudolikelihood
3) MDL+SBM：PseudoIsingBlockState(X, has_zero=True)
4) L1：PseudoIsingBlockState(X, has_zero=True, disable_xdist=True, disable_tdist=True)
        再用 5-fold cross-validation 选 λ
5) panel (d)：比较 L1、MDL、MDL+SBM 的 mean held-out log-likelihood
6) panel (b) 的着色：对 L1 重建网络再后验拟合 SBM

重要说明：
- 论文明确给出了“理论模型/比较口径/最终边数”，但没有公开 Fig.3 的
  精确 λ 扫描网格、初始随机种子、停止轮数、最终作图布局参数。
- 因此：这份代码会严格遵守“已公开的方法学口径”，并用更严格的收敛标准来逼近结果；
  但若想像论文图片那样像素级一致，通常还需要继续调 λ 网格与布局随机种子。
"""

import os
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import graph_tool.all as gt


# ============================================================
# 固定本地路径（按你的 PyCharm 路径写死）
# ============================================================

NPZ_PATH = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz"
OUTDIR = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/out_fig3_prx2025_strict"

SEED = 1
N_FOLDS = 5

# 论文给出了 L1 + fivefold CV，但没有给出精确 λ 网格。
# 这里用“粗扫 + 局部细化”两阶段搜索，尽量接近论文口径。
LAMBDA_GRID_COARSE = np.geomspace(0.2, 300.0, 22)
LAMBDA_REFINE_POINTS = 9   # 在 coarse best 两侧再细化

# 收敛参数（比 demo 更严格）
MAX_ROUNDS_MAIN = 40
MAX_ROUNDS_CV = 25
NITER_MAIN = 10
NITER_CV = 10
TOL = 1e-8

# 论文中报告的结果，作为对照
PAPER_TARGETS = {
    "MDL_edges": 1540,
    "L1_edges": 10911,
}


# ============================================================
# 通用工具
# ============================================================

def make_outdir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_npz(npz_path: str):
    z = np.load(npz_path, allow_pickle=True)
    X = z["X"].astype(np.int8)
    meta = {}
    for k in z.files:
        if k != "X":
            meta[k] = z[k]
    return X, meta


def to_numpy_prop(prop, n=None, dtype=float):
    for attr in ("fa", "a"):
        if hasattr(prop, attr):
            try:
                return np.asarray(getattr(prop, attr), dtype=dtype)
            except Exception:
                pass
    if n is None:
        raise ValueError("Need n when converting property map manually.")
    out = np.empty(n, dtype=dtype)
    for i in range(n):
        out[i] = prop[i]
    return out


def same_block_prop_to_numpy(bprop, n):
    out = np.empty(n, dtype=int)
    for i in range(n):
        out[i] = int(bprop[i])
    return out


def state_to_dense(state, n):
    """
    从 PseudoIsingBlockState 中取出：
    - latent graph g
    - edge weights xprop
    - dense symmetric weight matrix W
    - node fields theta
    """
    g = state.get_graph()
    xprop = state.get_x()
    tprop = state.get_theta()

    W = np.zeros((n, n), dtype=float)
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = float(xprop[e])
        W[u, v] = w
        W[v, u] = w

    theta = to_numpy_prop(tprop, n=n, dtype=float)
    return g, xprop, W, theta


def get_level0_bstate_from_state(state):
    bstate = state.get_block_state()
    if hasattr(bstate, "levels"):
        return bstate.levels[0]
    return bstate


def get_blocks_from_state(state, n):
    level0 = get_level0_bstate_from_state(state)
    return same_block_prop_to_numpy(level0.get_blocks(), n)


def edge_list_from_graph(g, xprop, names=None):
    rows = []
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = float(xprop[e])
        row = {"u": u, "v": v, "weight": w}
        if names is not None:
            row["name_u"] = str(names[u])
            row["name_v"] = str(names[v])
        rows.append(row)
    return pd.DataFrame(rows)


def stable_log1p_2cosh(h):
    """
    稳定计算 log(1 + 2 cosh(h))
    公式：
        1 + e^h + e^{-h}
    """
    a = np.abs(h)
    return a + np.log(np.exp(-a) + np.exp(h - a) + np.exp(-h - a))


def heldout_loglik_zero_ising(X_test, W, theta):
    """
    zero-valued Ising pseudologlikelihood:
        sum_{i,m} [ x_im h_im - log(1 + 2 cosh(h_im)) ]
        h_im = sum_j W_ij x_jm + theta_i
    """
    H = W @ X_test + theta[:, None]
    ll = np.sum(X_test * H - stable_log1p_2cosh(H))
    return float(ll)


def make_folds(M, n_folds=5, seed=1):
    rng = np.random.default_rng(seed)
    idx = np.arange(M)
    rng.shuffle(idx)
    chunks = np.array_split(idx, n_folds)
    folds = []
    for k in range(n_folds):
        test_idx = np.sort(chunks[k])
        train_idx = np.sort(np.setdiff1d(idx, test_idx))
        folds.append((train_idx, test_idx))
    return folds


# ============================================================
# 拟合函数
# ============================================================

def greedy_optimize_state(state, max_rounds=30, niter=10, tol=1e-8, verbose=True, tag="fit"):
    hist = []
    last_abs = None

    for r in range(1, max_rounds + 1):
        ret = state.mcmc_sweep(beta=np.inf, niter=niter, verbose=False)
        dS = float(ret[0])
        hist.append(dS)

        try:
            E = int(state.get_graph().num_edges())
        except Exception:
            E = -1

        if verbose:
            print(f"[{tag}] round={r:02d}  dS={dS:.12g}  E={E}")

        adS = abs(dS)
        if adS < tol:
            break
        if last_abs is not None and abs(last_abs - adS) < tol * 0.1:
            break
        last_abs = adS

    return hist


def fit_mdl_sbm(X, max_rounds, niter, tol, verbose=True, tag="MDL+SBM"):
    state = gt.PseudoIsingBlockState(
        X,
        has_zero=True,
        directed=False,
        self_loops=False,
    )
    hist = greedy_optimize_state(
        state,
        max_rounds=max_rounds,
        niter=niter,
        tol=tol,
        verbose=verbose,
        tag=tag,
    )
    return state, hist


def fit_mdl_no_sbm(X, max_rounds, niter, tol, verbose=True, tag="MDL-noSBM"):
    state = gt.PseudoIsingBlockState(
        X,
        has_zero=True,
        directed=False,
        self_loops=False,
    )
    # 去掉 SBM 描述长度项，对应 Fig.3(d) 里的 MDL without SBM
    state.update_entropy_args(sbm=False)

    hist = greedy_optimize_state(
        state,
        max_rounds=max_rounds,
        niter=niter,
        tol=tol,
        verbose=verbose,
        tag=tag,
    )
    return state, hist


def fit_l1(X, lam, max_rounds, niter, tol, verbose=True, tag="L1"):
    state = gt.PseudoIsingBlockState(
        X,
        has_zero=True,
        disable_xdist=True,
        disable_tdist=True,
        directed=False,
        self_loops=False,
    )
    state.update_entropy_args(xl1=float(lam))

    hist = greedy_optimize_state(
        state,
        max_rounds=max_rounds,
        niter=niter,
        tol=tol,
        verbose=verbose,
        tag=f"{tag}(lam={lam:.6g})",
    )
    return state, hist


# ============================================================
# L1 交叉验证：粗扫 + 局部细化
# ============================================================

def eval_l1_grid(X, lambda_grid, folds, max_rounds, niter, tol, verbose=True):
    rows = []
    N = X.shape[0]

    for lam in lambda_grid:
        if verbose:
            print("\n" + "=" * 88)
            print(f"[L1-CV] lambda = {lam:.12g}")

        for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
            Xtr = X[:, train_idx]
            Xte = X[:, test_idx]

            if verbose:
                print(f"[L1-CV] fold {fold_id}/{len(folds)}  trainM={Xtr.shape[1]}  testM={Xte.shape[1]}")

            state, hist = fit_l1(
                Xtr,
                lam=lam,
                max_rounds=max_rounds,
                niter=niter,
                tol=tol,
                verbose=verbose,
                tag=f"L1-CV fold{fold_id}",
            )
            g, xprop, W, theta = state_to_dense(state, N)
            ll = heldout_loglik_zero_ising(Xte, W, theta)

            rows.append({
                "lambda": float(lam),
                "fold": fold_id,
                "heldout_loglik": float(ll),
                "edges": int(g.num_edges()),
                "last_dS": float(hist[-1]) if hist else np.nan,
            })

            if verbose:
                print(f"[L1-CV] fold={fold_id}  heldout_loglik={ll:.6f}  E={g.num_edges()}")

    df = pd.DataFrame(rows)
    grp = (
        df.groupby("lambda", as_index=False)
          .agg(
              mean_heldout_loglik=("heldout_loglik", "mean"),
              std_heldout_loglik=("heldout_loglik", "std"),
              mean_edges=("edges", "mean"),
              std_edges=("edges", "std"),
          )
          .sort_values("lambda")
          .reset_index(drop=True)
    )
    best_lambda = float(grp.loc[grp["mean_heldout_loglik"].idxmax(), "lambda"])
    return df, grp, best_lambda


def refine_lambda_grid(best_lambda, coarse_grid, n_points=9):
    coarse = np.array(sorted(set(float(x) for x in coarse_grid)))
    pos = np.argmin(np.abs(coarse - best_lambda))

    left = coarse[max(pos - 1, 0)]
    right = coarse[min(pos + 1, len(coarse) - 1)]

    if left == right:
        left = best_lambda / 2.0
        right = best_lambda * 2.0

    lo = min(left, best_lambda)
    hi = max(right, best_lambda)

    refined = np.geomspace(lo, hi, n_points)
    merged = np.array(sorted(set([float(x) for x in refined] + [float(best_lambda)])))
    return merged


# ============================================================
# 画图
# ============================================================

def plot_weight_distributions(mdl_weights, l1_weights, out_png):
    plt.figure(figsize=(7.8, 4.5))
    bins = 60

    if len(l1_weights) > 0:
        plt.hist(l1_weights, bins=bins, density=True, alpha=0.55, label="L1 + 5-fold CV")
    if len(mdl_weights) > 0:
        plt.hist(mdl_weights, bins=bins, density=True, alpha=0.55, label="MDL + SBM")

    plt.yscale("log")
    plt.xlabel("Inferred edge weight")
    plt.ylabel("Probability density")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close()


def plot_cv_panel(method_to_scores, out_png):
    methods = list(method_to_scores.keys())
    means = [np.mean(method_to_scores[m]) for m in methods]
    stds = [np.std(method_to_scores[m], ddof=1) if len(method_to_scores[m]) > 1 else 0.0 for m in methods]

    plt.figure(figsize=(5.8, 4.5))
    x = np.arange(len(methods))
    plt.errorbar(x, means, yerr=stds, fmt='o', capsize=4)
    plt.xticks(x, methods, rotation=15)
    plt.ylabel("Mean held-out log-likelihood")
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close()


def plot_cd_combined(mdl_weights, l1_weights, method_to_scores, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))

    bins = 60
    if len(l1_weights) > 0:
        axes[0].hist(l1_weights, bins=bins, density=True, alpha=0.55, label="L1 + 5-fold CV")
    if len(mdl_weights) > 0:
        axes[0].hist(mdl_weights, bins=bins, density=True, alpha=0.55, label="MDL + SBM")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Inferred edge weight")
    axes[0].set_ylabel("Probability density")
    axes[0].set_title("(c) Weight distributions")
    axes[0].legend(frameon=False)

    methods = list(method_to_scores.keys())
    means = [np.mean(method_to_scores[m]) for m in methods]
    stds = [np.std(method_to_scores[m], ddof=1) if len(method_to_scores[m]) > 1 else 0.0 for m in methods]
    x = np.arange(len(methods))
    axes[1].errorbar(x, means, yerr=stds, fmt='o', capsize=4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=15)
    axes[1].set_ylabel("Mean held-out log-likelihood")
    axes[1].set_title("(d) 5-fold CV")

    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def fit_sbm_to_graph_for_coloring(g):
    # panel (b) 论文说对 L1 重建结果再拟合 SBM 取分组
    bstate = gt.minimize_nested_blockmodel_dl(g)
    if hasattr(bstate, "levels"):
        level0 = bstate.levels[0]
    else:
        level0 = bstate
    return bstate, level0


def try_draw_mdl_network(state, out_pdf, seed=1):
    try:
        g = state.get_graph()
        x = state.get_x()
        level0 = get_level0_bstate_from_state(state)

        # 为了图像稳定性，固定随机种子
        gt.seed_rng(seed)
        pos = gt.sfdp_layout(g, groups=level0.get_blocks(), gamma=0.06)
        max_abs = max(1e-12, np.max(np.abs(to_numpy_prop(x, dtype=float))))
        cnorm = mcolors.Normalize(vmin=-max_abs, vmax=max_abs)

        level0.draw(
            pos=pos,
            vertex_text=None,
            edge_gradient=[],
            edge_pen_width=gt.prop_to_size(x.t(abs), mi=0.2, ma=4.5, power=1),
            edge_color=x,
            ecmap=plt.cm.coolwarm_r,
            ecnorm=cnorm,
            output=str(out_pdf),
        )
        return True
    except Exception as e:
        print(f"[warn] failed drawing MDL network: {e}")
        return False


def try_draw_l1_network(g, xprop, level0, out_pdf, seed=1):
    try:
        gt.seed_rng(seed)
        pos = gt.sfdp_layout(g, groups=level0.get_blocks(), gamma=0.06)
        max_abs = max(1e-12, np.max(np.abs(to_numpy_prop(xprop, dtype=float))))
        cnorm = mcolors.Normalize(vmin=-max_abs, vmax=max_abs)

        level0.draw(
            pos=pos,
            vertex_text=None,
            edge_gradient=[],
            edge_pen_width=gt.prop_to_size(xprop.t(abs), mi=0.2, ma=4.5, power=1),
            edge_color=xprop,
            ecmap=plt.cm.coolwarm_r,
            ecnorm=cnorm,
            output=str(out_pdf),
        )
        return True
    except Exception as e:
        print(f"[warn] failed drawing L1 network: {e}")
        return False


# ============================================================
# 主程序
# ============================================================

def main():
    np.random.seed(SEED)
    gt.seed_rng(SEED)
    outdir = make_outdir(OUTDIR)

    # ----------------------------
    # 读数据
    # ----------------------------
    X, meta = load_npz(NPZ_PATH)
    names = meta.get("names", np.array([f"node_{i}" for i in range(X.shape[0])], dtype=object))
    parties = meta.get("parties", np.array([""] * X.shape[0], dtype=object))
    N, M = X.shape

    print("=" * 88)
    print("[data]")
    print(f"NPZ_PATH = {NPZ_PATH}")
    print(f"OUTDIR   = {OUTDIR}")
    print(f"shape    = {X.shape}")
    vals, cnts = np.unique(X, return_counts=True)
    print(f"values   = {dict(zip(vals.tolist(), cnts.tolist()))}")
    print(f"nonzero votes per deputy: min={(X != 0).sum(axis=1).min()}, "
          f"median={np.median((X != 0).sum(axis=1))}, max={(X != 0).sum(axis=1).max()}")

    # 按论文，使用 static zero-valued Ising independent samples
    folds = make_folds(M, n_folds=N_FOLDS, seed=SEED)

    # ----------------------------
    # 1) MDL + SBM（主结果）
    # ----------------------------
    print("\n" + "=" * 88)
    print("[1/5] Fit MDL + SBM on full data")
    mdl_state, mdl_hist = fit_mdl_sbm(
        X,
        max_rounds=MAX_ROUNDS_MAIN,
        niter=NITER_MAIN,
        tol=TOL,
        verbose=True,
        tag="MDL+SBM",
    )
    mdl_g, mdl_xprop, mdl_W, mdl_theta = state_to_dense(mdl_state, N)
    mdl_blocks = get_blocks_from_state(mdl_state, N)
    mdl_edges = int(mdl_g.num_edges())

    try:
        mdl_xvals = np.array(mdl_state.get_xvals(), dtype=float)
        mdl_xhist = np.array(mdl_state.get_xhist(), dtype=float)
    except Exception:
        mdl_xvals = np.array([])
        mdl_xhist = np.array([])

    # ----------------------------
    # 2) MDL without SBM（full data）
    # ----------------------------
    print("\n" + "=" * 88)
    print("[2/5] Fit MDL without SBM on full data")
    mdl0_state, mdl0_hist = fit_mdl_no_sbm(
        X,
        max_rounds=MAX_ROUNDS_MAIN,
        niter=NITER_MAIN,
        tol=TOL,
        verbose=True,
        tag="MDL-noSBM",
    )
    mdl0_g, mdl0_xprop, mdl0_W, mdl0_theta = state_to_dense(mdl0_state, N)
    mdl0_edges = int(mdl0_g.num_edges())

    # ----------------------------
    # 3) L1 + fivefold CV
    # ----------------------------
    print("\n" + "=" * 88)
    print("[3/5] L1 + fivefold CV: coarse grid")
    cv_df_coarse, cv_grp_coarse, best_lambda_coarse = eval_l1_grid(
        X, LAMBDA_GRID_COARSE, folds,
        max_rounds=MAX_ROUNDS_CV,
        niter=NITER_CV,
        tol=TOL,
        verbose=True,
    )

    lambda_grid_refined = refine_lambda_grid(best_lambda_coarse, LAMBDA_GRID_COARSE, n_points=LAMBDA_REFINE_POINTS)
    print("\n" + "=" * 88)
    print(f"[3/5] L1 + fivefold CV: refine around coarse best lambda = {best_lambda_coarse:.12g}")
    print(f"[3/5] refined grid = {lambda_grid_refined.tolist()}")

    cv_df_refined, cv_grp_refined, best_lambda = eval_l1_grid(
        X, lambda_grid_refined, folds,
        max_rounds=MAX_ROUNDS_CV,
        niter=NITER_CV,
        tol=TOL,
        verbose=True,
    )

    # 合并去重
    cv_df = pd.concat([cv_df_coarse, cv_df_refined], ignore_index=True)
    cv_df = cv_df.drop_duplicates(subset=["lambda", "fold"]).sort_values(["lambda", "fold"]).reset_index(drop=True)
    cv_grp = (
        cv_df.groupby("lambda", as_index=False)
             .agg(
                 mean_heldout_loglik=("heldout_loglik", "mean"),
                 std_heldout_loglik=("heldout_loglik", "std"),
                 mean_edges=("edges", "mean"),
                 std_edges=("edges", "std"),
             )
             .sort_values("lambda")
             .reset_index(drop=True)
    )
    best_lambda = float(cv_grp.loc[cv_grp["mean_heldout_loglik"].idxmax(), "lambda"])
    print(f"\n[L1-CV] FINAL best lambda = {best_lambda:.12g}")

    # ----------------------------
    # 4) 用最佳 λ 在全数据 refit L1
    # ----------------------------
    print("\n" + "=" * 88)
    print("[4/5] Refit L1 on full data with best lambda")
    l1_state, l1_hist = fit_l1(
        X,
        lam=best_lambda,
        max_rounds=MAX_ROUNDS_MAIN,
        niter=NITER_MAIN,
        tol=TOL,
        verbose=True,
        tag="L1-full",
    )
    l1_g, l1_xprop, l1_W, l1_theta = state_to_dense(l1_state, N)
    l1_edges = int(l1_g.num_edges())

    # 对 L1 结果再拟合 SBM 取颜色分组（对应 Fig.3(b) 说明）
    print("\n" + "=" * 88)
    print("[4/5] Fit SBM a posteriori on L1 graph for coloring")
    l1_bstate, l1_level0 = fit_sbm_to_graph_for_coloring(l1_g)
    l1_blocks = same_block_prop_to_numpy(l1_level0.get_blocks(), N)

    # ----------------------------
    # 5) 在同样的五个 folds 上评估 MDL / MDL+SBM held-out likelihood
    # ----------------------------
    print("\n" + "=" * 88)
    print("[5/5] Evaluate held-out likelihood for MDL and MDL+SBM on same folds")

    l1_scores = []
    mdl_scores = []
    mdl0_scores = []

    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        Xtr = X[:, train_idx]
        Xte = X[:, test_idx]

        print(f"[heldout] fold {fold_id}/{N_FOLDS}  trainM={Xtr.shape[1]}  testM={Xte.shape[1]}")

        # L1
        s_l1, _ = fit_l1(
            Xtr, best_lambda,
            max_rounds=MAX_ROUNDS_CV,
            niter=NITER_CV,
            tol=TOL,
            verbose=False,
            tag=f"L1-heldout-fold{fold_id}",
        )
        _, _, W_l1, t_l1 = state_to_dense(s_l1, N)
        ll_l1 = heldout_loglik_zero_ising(Xte, W_l1, t_l1)
        l1_scores.append(ll_l1)

        # MDL + SBM
        s_mdl, _ = fit_mdl_sbm(
            Xtr,
            max_rounds=MAX_ROUNDS_CV,
            niter=NITER_CV,
            tol=TOL,
            verbose=False,
            tag=f"MDL-heldout-fold{fold_id}",
        )
        _, _, W_mdl, t_mdl = state_to_dense(s_mdl, N)
        ll_mdl = heldout_loglik_zero_ising(Xte, W_mdl, t_mdl)
        mdl_scores.append(ll_mdl)

        # MDL without SBM
        s_mdl0, _ = fit_mdl_no_sbm(
            Xtr,
            max_rounds=MAX_ROUNDS_CV,
            niter=NITER_CV,
            tol=TOL,
            verbose=False,
            tag=f"MDLnoSBM-heldout-fold{fold_id}",
        )
        _, _, W_mdl0, t_mdl0 = state_to_dense(s_mdl0, N)
        ll_mdl0 = heldout_loglik_zero_ising(Xte, W_mdl0, t_mdl0)
        mdl0_scores.append(ll_mdl0)

        print(f"[heldout] fold={fold_id}  L1={ll_l1:.6f}  MDL={ll_mdl0:.6f}  MDL+SBM={ll_mdl:.6f}")

    # ----------------------------
    # 保存结果
    # ----------------------------
    mdl_weights = np.array([float(mdl_xprop[e]) for e in mdl_g.edges()], dtype=float)
    l1_weights = np.array([float(l1_xprop[e]) for e in l1_g.edges()], dtype=float)

    plot_weight_distributions(mdl_weights, l1_weights, outdir / "fig3c_weight_distributions.png")
    method_to_scores = {
        "L1 + CV": l1_scores,
        "MDL": mdl0_scores,
        "MDL + SBM": mdl_scores,
    }
    plot_cv_panel(method_to_scores, outdir / "fig3d_cv_comparison.png")
    plot_cd_combined(mdl_weights, l1_weights, method_to_scores, outdir / "fig3_cd_combined.png")

    # 尝试画网络图
    drew_a = try_draw_mdl_network(mdl_state, outdir / "fig3a_mdl_sbm_network.pdf", seed=SEED)
    drew_b = try_draw_l1_network(l1_g, l1_xprop, l1_level0, outdir / "fig3b_l1_network.pdf", seed=SEED)

    # CSV / JSON
    cv_df.to_csv(outdir / "l1_cv_all_folds.csv", index=False)
    cv_grp.to_csv(outdir / "l1_cv_summary.csv", index=False)
    edge_list_from_graph(mdl_g, mdl_xprop, names=names).to_csv(outdir / "mdl_sbm_edges.csv", index=False)
    edge_list_from_graph(l1_g, l1_xprop, names=names).to_csv(outdir / "l1_best_edges.csv", index=False)

    node_df = pd.DataFrame({
        "idx": np.arange(N),
        "name": names.astype(object),
        "party": parties.astype(object) if hasattr(parties, "astype") else parties,
        "mdl_block": mdl_blocks,
        "l1_block": l1_blocks,
        "theta_mdl": mdl_theta,
        "theta_l1": l1_theta,
        "nonzero_votes": (X != 0).sum(axis=1),
    })
    node_df.to_csv(outdir / "node_metadata_with_blocks.csv", index=False)

    summary = {
        "data_shape": [int(N), int(M)],
        "value_counts": {str(v): int(c) for v, c in zip(vals, cnts)},
        "paper_targets": PAPER_TARGETS,
        "mdl_sbm": {
            "edges": int(mdl_edges),
            "weights_unique_categories": mdl_xvals.tolist() if mdl_xvals.size else [],
            "weights_category_counts": mdl_xhist.tolist() if mdl_xhist.size else [],
            "fit_dS_history": [float(x) for x in mdl_hist],
            "heldout_scores_5fold": [float(x) for x in mdl_scores],
            "heldout_mean": float(np.mean(mdl_scores)),
        },
        "mdl_no_sbm": {
            "edges": int(mdl0_edges),
            "fit_dS_history": [float(x) for x in mdl0_hist],
            "heldout_scores_5fold": [float(x) for x in mdl0_scores],
            "heldout_mean": float(np.mean(mdl0_scores)),
        },
        "l1_cv": {
            "best_lambda": float(best_lambda),
            "full_refit_edges": int(l1_edges),
            "fit_dS_history": [float(x) for x in l1_hist],
            "heldout_scores_5fold": [float(x) for x in l1_scores],
            "heldout_mean": float(np.mean(l1_scores)),
        },
        "draw_success": {
            "fig3a_mdl_sbm_network_pdf": bool(drew_a),
            "fig3b_l1_network_pdf": bool(drew_b),
        }
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # README
    readme = f"""
Strict PRX2025 Fig.3 reproduction
=================================

Input:
  {NPZ_PATH}

Output:
  {OUTDIR}

Data:
  N = {N}
  M = {M}
  value counts = {dict(zip(vals.tolist(), cnts.tolist()))}

Reported in paper:
  MDL edges = {PAPER_TARGETS['MDL_edges']}
  L1 edges  = {PAPER_TARGETS['L1_edges']}

Obtained here:
  MDL + SBM edges = {mdl_edges}
  MDL without SBM edges = {mdl0_edges}
  L1 best lambda = {best_lambda}
  L1 full-data edges = {l1_edges}

Held-out mean log-likelihood:
  L1 + CV    = {np.mean(l1_scores):.6f}
  MDL        = {np.mean(mdl0_scores):.6f}
  MDL + SBM  = {np.mean(mdl_scores):.6f}

Saved files:
  - summary.json
  - l1_cv_all_folds.csv
  - l1_cv_summary.csv
  - mdl_sbm_edges.csv
  - l1_best_edges.csv
  - node_metadata_with_blocks.csv
  - fig3c_weight_distributions.png
  - fig3d_cv_comparison.png
  - fig3_cd_combined.png
  - fig3a_mdl_sbm_network.pdf
  - fig3b_l1_network.pdf
"""
    (outdir / "README_reproduction.txt").write_text(readme, encoding="utf-8")

    print("\n" + "=" * 88)
    print(readme)
    print("=" * 88)
    print("[done] all results saved.")


if __name__ == "__main__":
    main()
