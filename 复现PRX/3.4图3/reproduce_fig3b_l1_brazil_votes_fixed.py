#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修正版 v3：
1) 兼容 graph-tool 2.98 下 get_theta() 的多种返回形式；
2) 若 get_theta() 返回 nan/inf 或形状异常，则根据已拟合 W 和训练数据重新估计 theta；
3) 用稳定的三值 softmax/logsumexp 计算 held-out，避免 NaN；
4) full-fit 不再依赖容易出兼容问题的 state.get_S()。
"""

import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

import graph_tool.all as gt


def stable_log_1_plus_2cosh(h: np.ndarray) -> np.ndarray:
    ah = np.abs(h)
    return ah + np.log1p(np.exp(-ah) + np.exp(-2.0 * ah))


def trinary_mean_var_from_field(H: np.ndarray):
    """对三值状态 x in {-1,0,1}，给定场 H，返回 E[x|H] 与 Var[x|H]。"""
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


def default_theta_init_from_data(X: np.ndarray) -> np.ndarray:
    """仅由边际频率给一个稳健初值：theta≈0.5 log(P(+1)/P(-1))。"""
    xp = np.count_nonzero(X > 0, axis=1).astype(float)
    xm = np.count_nonzero(X < 0, axis=1).astype(float)
    eps = 0.5
    return 0.5 * np.log((xp + eps) / (xm + eps))


def estimate_theta_from_W_and_data(X: np.ndarray, W: np.ndarray, theta_init=None, max_iter: int = 40, tol: float = 1e-8, verbose: bool = False) -> np.ndarray:
    """
    当 state.get_theta() 在 graph-tool 2.98 下不可用/含 nan/inf 时，
    固定已经拟合好的 W，用训练数据重新最大化三值伪似然，估计每个节点的 theta_i。

    对固定 W，theta_i 彼此可分，但这里用向量化 Newton 同时更新所有节点。
    """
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
                theta[bad] = default_theta_init_from_data(Xf)[bad]

    X_signed = Xf
    for it in range(1, max_iter + 1):
        H = H0 + theta[:, None]
        mean, var = trinary_mean_var_from_field(H)
        g = np.sum(X_signed - mean, axis=1)
        h = -np.sum(var, axis=1) - 1e-12
        step = g / h
        step = np.clip(step, -5.0, 5.0)
        theta_new = theta - step
        theta_new = np.nan_to_num(theta_new, nan=0.0, posinf=1e6, neginf=-1e6)
        delta = np.max(np.abs(theta_new - theta))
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
        raw = normalize_theta(state.get_theta(), N)
        ok = np.isfinite(raw).all()
    except Exception:
        ok = False

    if ok:
        return raw

    if verbose:
        print('[warn] state.get_theta() 不可直接使用（形状异常或含 nan/inf），改为基于 W 和训练数据重新估计 theta。')
    init = None
    if raw is not None and np.size(raw) == N:
        init = np.asarray(raw, dtype=float)
    return estimate_theta_from_W_and_data(X_train, W, theta_init=init, verbose=verbose)


def normalize_theta(theta_like, N: int) -> np.ndarray:
    """把 graph-tool 返回的 theta 统一整理成 shape=(N,) 的 numpy 数组。"""
    obj = theta_like

    # 若返回多个分量，只取第一个分量（Ising 通常只有一个）
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return np.zeros(N, dtype=float)
        obj = obj[0]

    # graph-tool 属性图
    if hasattr(obj, "fa"):
        arr = np.asarray(obj.fa, dtype=float)
    elif hasattr(obj, "a"):
        arr = np.asarray(obj.a, dtype=float)
    else:
        arr = np.asarray(obj, dtype=float)

    arr = np.atleast_1d(arr).astype(float, copy=False).reshape(-1)

    if arr.size == N:
        return arr.copy()
    if arr.size == 1:
        # graph-tool 某些配置下可能返回全局标量；这里广播成长度 N
        return np.full(N, float(arr[0]), dtype=float)

    raise ValueError(
        f"theta 的长度异常：theta.size={arr.size}, 但 N={N}。"
        f"请打印 type(state.get_theta()) 和其内容进一步检查。"
    )


def zero_ising_pseudoll(X: np.ndarray, W: np.ndarray, theta) -> float:
    """三值(-1/0/1) Ising 的伪似然（log pseudolikelihood）。

    直接用 softmax/logsumexp 形式计算，避免出现 inf-inf 或 0*inf 导致的 NaN。
    """
    theta = normalize_theta(theta, X.shape[0])

    # 计算局域场 H_i^t = sum_j W_ij x_j^t + theta_i
    H = (W @ X) + theta[:, None]

    # 防止数值溢出：若出现 inf/nan，统一截断到一个很大的有限值
    H = np.nan_to_num(H, nan=0.0, posinf=1e6, neginf=-1e6)

    # logits: [0, +H, -H]
    m = np.maximum(0.0, np.abs(H))
    # logZ = log(exp(0)+exp(H)+exp(-H)) = m + log(exp(-m)+exp(H-m)+exp(-H-m))
    logZ = m + np.log(np.exp(-m) + np.exp(H - m) + np.exp(-H - m))

    logp0 = -logZ
    logp1 = H - logZ
    logpm1 = -H - logZ

    ll = np.where(X == 0, logp0, np.where(X > 0, logp1, logpm1)).sum()
    return float(ll)


def state_to_dense_params(state):
    g = state.get_graph()
    x = state.get_x()
    N = g.num_vertices()

    W = np.zeros((N, N), dtype=float)
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = float(x[e])
        W[u, v] = w
        W[v, u] = w

    # 防止极端情况下出现非有限值（inf/nan）导致后续 held-out 计算 NaN
    if not np.isfinite(W).all():
        bad = np.size(W) - np.count_nonzero(np.isfinite(W))
        print(f"[warn] W has {bad} non-finite entries; clipping to finite range.")
        W = np.nan_to_num(W, nan=0.0, posinf=1e6, neginf=-1e6)

    theta = None
    try:
        theta = normalize_theta(state.get_theta(), N)
    except Exception:
        theta = None
    return W, theta, g, x


def count_nonzero_edges_from_dense(W: np.ndarray, tol: float = 1e-14) -> int:
    iu = np.triu_indices_from(W, k=1)
    return int(np.count_nonzero(np.abs(W[iu]) > tol))


def load_votes_npz(path: str) -> dict:
    z = np.load(path, allow_pickle=True)
    out = {k: z[k] for k in z.files}
    if "X" not in out:
        raise KeyError(f"NPZ 文件里没有键 'X'：{path}")
    return out


def make_column_kfold_splits(M: int, n_splits: int = 5, seed: int = 1):
    rng = np.random.default_rng(seed)
    idx = np.arange(M)
    rng.shuffle(idx)
    folds = np.array_split(idx, n_splits)
    splits = []
    for k in range(n_splits):
        test_idx = np.sort(folds[k])
        train_idx = np.sort(np.concatenate([folds[i] for i in range(n_splits) if i != k]))
        splits.append((train_idx, test_idx))
    return splits


def init_l1_state(X_train: np.ndarray, lam: float):
    state = gt.PseudoIsingBlockState(
        X_train,
        has_zero=True,
        disable_xdist=True,
        disable_tdist=True,
        directed=False,
        self_loops=False,
    )
    state.update_entropy_args(xl1=float(lam), sbm=False)
    return state


def greedy_fit_l1_state(state, max_rounds=25, sweep_niter=10, tol=1e-3, verbose=True):
    prev_S = float(state.entropy())
    if verbose:
        print(f"[fit] init entropy = {prev_S:.6f}")

    history = []
    small_count = 0
    for r in range(1, max_rounds + 1):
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
        dS = float(ret[0])
        cur_S = float(state.entropy())
        improvement = prev_S - cur_S
        history.append((r, dS, improvement, cur_S))
        if verbose:
            print(f"[fit] round={r:02d}  dS={dS: .6f}  improvement={improvement: .6f}  S={cur_S:.6f}")
        if abs(improvement) < tol:
            small_count += 1
        else:
            small_count = 0
        prev_S = cur_S
        if small_count >= 2:
            break
    return state, history


def heldout_score_for_lambda(X, splits, lam, fit_rounds, sweep_niter, tol, verbose):
    fold_scores = []
    fold_per_entries = []
    fold_meta = []

    for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
        X_train = X[:, train_idx]
        X_test = X[:, test_idx]

        if verbose:
            print("\n" + "-" * 96)
            print(f"[cv] lambda={lam:.6g}  fold={fold_id}/{len(splits)}  trainM={X_train.shape[1]}  testM={X_test.shape[1]}")

        state = init_l1_state(X_train, lam)
        state, hist = greedy_fit_l1_state(
            state,
            max_rounds=fit_rounds,
            sweep_niter=sweep_niter,
            tol=tol,
            verbose=verbose,
        )

        W, _, g, _ = state_to_dense_params(state)
        theta = resolve_theta_for_state(state, X_train, W, verbose=verbose)
        ll = zero_ising_pseudoll(X_test, W, theta)
        ll_per_entry = ll / (X_test.shape[0] * X_test.shape[1])
        E = count_nonzero_edges_from_dense(W)

        fold_scores.append(ll)
        fold_per_entries.append(ll_per_entry)
        fold_meta.append({
            "fold": fold_id,
            "lambda": float(lam),
            "heldout_ll_total": float(ll),
            "heldout_ll_per_entry": float(ll_per_entry),
            "E_train_fit": int(E),
            "rounds": len(hist),
        })

        if verbose:
            print(f"[cv] lambda={lam:.6g}  fold={fold_id}  heldout_total={ll:.6f}  per_entry={ll_per_entry:.8f}  E={E}")

    mean_total = float(np.mean(fold_scores))
    mean_per_entry = float(np.mean(fold_per_entries))
    return mean_total, mean_per_entry, fold_meta


def scan_lambda_cv(X, lambdas, splits, fit_rounds, sweep_niter, tol, verbose):
    results = []
    all_fold_rows = []

    print("=" * 96)
    print("[cv-scan] Start 5-fold CV for L1")
    print(f"[cv-scan] lambda grid = {np.array2string(lambdas, precision=4, separator=', ')}")
    print("=" * 96)

    for lam in lambdas:
        mean_total, mean_per_entry, fold_meta = heldout_score_for_lambda(
            X=X,
            splits=splits,
            lam=float(lam),
            fit_rounds=fit_rounds,
            sweep_niter=sweep_niter,
            tol=tol,
            verbose=verbose,
        )
        results.append({
            "lambda": float(lam),
            "heldout_mean_total": float(mean_total),
            "heldout_mean_per_entry": float(mean_per_entry),
        })
        all_fold_rows.extend(fold_meta)
        print("\n" + "[cv-scan]" + "-" * 84)
        print(f"[cv-scan] lambda={lam:.6g}  mean_heldout_total={mean_total:.6f}  mean_per_entry={mean_per_entry:.8f}")
        print("[cv-scan]" + "-" * 84)

    best = max(results, key=lambda d: d["heldout_mean_total"])
    return best, results, all_fold_rows


def fit_full_l1(X, lam, fit_rounds, sweep_niter, tol, verbose=True):
    print("\n" + "=" * 96)
    print(f"[full-fit] Refit on full data with best lambda = {lam:.6g}")
    print("=" * 96)
    state = init_l1_state(X, lam)
    state, hist = greedy_fit_l1_state(
        state,
        max_rounds=fit_rounds,
        sweep_niter=sweep_niter,
        tol=tol,
        verbose=verbose,
    )
    W, _, g, x = state_to_dense_params(state)
    theta = resolve_theta_for_state(state, X, W, verbose=verbose)
    E = count_nonzero_edges_from_dense(W)
    S_data_only = zero_ising_pseudoll(X, W, theta)
    print(f"[full-fit] data log-pseudolikelihood (computed) = {S_data_only:.6f}")
    print(f"[full-fit] number of nonzero edges E = {E}")
    return state, W, theta, g, x, hist


def fit_sbm_for_coloring(g: gt.Graph):
    print("\n" + "=" * 96)
    print("[sbm] Fitting SBM on the L1 reconstructed graph for node colors")
    print("=" * 96)
    try:
        bstate = gt.minimize_nested_blockmodel_dl(g, multilevel_mcmc_args=dict(beta=np.inf))
        leaf = bstate.levels[0]
        blocks = leaf.get_blocks()
        print(f"[sbm] nested SBM done. effective groups ~ {leaf.get_nonempty_B()}")
        return bstate, blocks
    except Exception as e:
        print(f"[sbm] nested SBM failed: {e}")
        print("[sbm] fall back to flat SBM...")
        bstate = gt.minimize_blockmodel_dl(g, multilevel_mcmc_args=dict(beta=np.inf))
        blocks = bstate.get_blocks()
        print(f"[sbm] flat SBM done. nonempty groups = {bstate.get_nonempty_B()}")
        return bstate, blocks


def save_edge_table(g, x, out_csv: Path):
    rows = []
    for e in g.edges():
        rows.append((int(e.source()), int(e.target()), float(x[e])))
    rows.sort(key=lambda t: -abs(t[2]))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["u", "v", "weight"])
        writer.writerows(rows)
    print(f"[save] edge list -> {out_csv}")


def draw_fig3b_style(g, x, blocks, out_png: Path, out_pdf: Path):
    print("\n" + "=" * 96)
    print("[draw] Drawing L1 reconstruction (Fig.3b-style)")
    print("=" * 96)

    abs_x = g.new_ep("double")
    vals = []
    for e in g.edges():
        val = abs(float(x[e]))
        abs_x[e] = val
        vals.append(val)

    vmax = max(vals) if vals else 1.0
    cnorm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    pos = gt.sfdp_layout(g, groups=blocks, eweight=abs_x, gamma=0.02, C=1.0)
    pen = gt.prop_to_size(abs_x, mi=0.08, ma=2.8, power=0.55)

    common_kwargs = dict(
        pos=pos,
        vertex_size=4.0,
        vertex_pen_width=0.0,
        vertex_fill_color=blocks,
        edge_pen_width=pen,
        edge_color=x,
        ecmap=matplotlib.cm.coolwarm_r,
        ecnorm=cnorm,
        bg_color="white",
        output_size=(1800, 1800),
    )

    gt.graph_draw(g, output=str(out_png), **common_kwargs)
    gt.graph_draw(g, output=str(out_pdf), **common_kwargs)
    print(f"[save] figure png -> {out_png}")
    print(f"[save] figure pdf -> {out_pdf}")


def draw_cv_curve(results, best_lambda: float, out_png: Path):
    lambdas = np.array([r["lambda"] for r in results], dtype=float)
    totals = np.array([r["heldout_mean_total"] for r in results], dtype=float)
    order = np.argsort(lambdas)
    lambdas = lambdas[order]
    totals = totals[order]

    plt.figure(figsize=(7, 4.8))
    plt.plot(lambdas, totals, marker="o")
    plt.axvline(best_lambda, linestyle="--")
    plt.xscale("log")
    plt.xlabel(r"$\lambda$")
    plt.ylabel("Mean held-out log-pseudolikelihood")
    plt.title("5-fold CV for L1 on Brazilian votes")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"[save] cv curve -> {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz  ")
    parser.add_argument("--out-dir", type=str, default="./out_fig3b_l1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fit-rounds", type=int, default=18)
    parser.add_argument("--sweep-niter", type=int, default=8)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--lambda-min", type=float, default=1.0)
    parser.add_argument("--lambda-max", type=float, default=1500.0)
    parser.add_argument("--lambda-num", type=int, default=12)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    verbose = not args.quiet
    gt.seed_rng(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = load_votes_npz(args.data)
    X = np.asarray(payload["X"], dtype=np.int8)

    print("=" * 96)
    print(f"[data] path = {args.data}")
    print(f"[data] X.shape = {X.shape}, unique = {np.unique(X)}")
    print("[paper target] N = 623, M = 619, states in {-1, 0, 1}")
    print("=" * 96)

    splits = make_column_kfold_splits(M=X.shape[1], n_splits=5, seed=args.seed)
    split_path = out_dir / f"shared_splits_5fold_seed{args.seed}.npz"
    np.savez(
        split_path,
        **{f"train_{k}": tr for k, (tr, te) in enumerate(splits)},
        **{f"test_{k}": te for k, (tr, te) in enumerate(splits)},
    )
    print(f"[save] splits -> {split_path}")

    lambdas = np.geomspace(args.lambda_min, args.lambda_max, args.lambda_num)
    best, results, all_fold_rows = scan_lambda_cv(
        X=X,
        lambdas=lambdas,
        splits=splits,
        fit_rounds=args.fit_rounds,
        sweep_niter=args.sweep_niter,
        tol=args.tol,
        verbose=verbose,
    )

    if args.refine and len(lambdas) >= 3:
        ordered = np.sort(lambdas)
        j = int(np.argmin(np.abs(ordered - best["lambda"])))
        lo = ordered[max(0, j - 1)]
        hi = ordered[min(len(ordered) - 1, j + 1)]
        refined = np.geomspace(lo, hi, 7)
        refined = np.unique(np.concatenate([refined, [best["lambda"]]]))
        print("\n" + "=" * 96)
        print(f"[refine] refine grid around best lambda={best['lambda']:.6g}: {refined}")
        print("=" * 96)
        best2, results2, all_fold_rows2 = scan_lambda_cv(
            X=X,
            lambdas=refined,
            splits=splits,
            fit_rounds=args.fit_rounds,
            sweep_niter=args.sweep_niter,
            tol=args.tol,
            verbose=verbose,
        )
        merged = {round(r["lambda"], 12): r for r in results}
        for r in results2:
            merged[round(r["lambda"], 12)] = r
        results = list(merged.values())
        all_fold_rows.extend(all_fold_rows2)
        best = max(results, key=lambda d: d["heldout_mean_total"])

    cv_csv = out_dir / "l1_cv_scan_results.csv"
    with open(cv_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["lambda", "heldout_mean_total", "heldout_mean_per_entry"])
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda d: d["lambda"]))
    print(f"[save] CV summary -> {cv_csv}")

    fold_csv = out_dir / "l1_cv_scan_fold_details.csv"
    with open(fold_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["fold", "lambda", "heldout_ll_total", "heldout_ll_per_entry", "E_train_fit", "rounds"])
        writer.writeheader()
        writer.writerows(all_fold_rows)
    print(f"[save] CV fold details -> {fold_csv}")

    draw_cv_curve(results, best_lambda=best["lambda"], out_png=out_dir / "l1_cv_curve.png")

    summary = {
        "data_path": args.data,
        "shape": list(X.shape),
        "seed": args.seed,
        "best_lambda": float(best["lambda"]),
        "fig3d_l1_heldout_mean_total": float(best["heldout_mean_total"]),
        "fig3d_l1_heldout_mean_per_entry": float(best["heldout_mean_per_entry"]),
        "lambda_grid": [float(x) for x in sorted([r["lambda"] for r in results])],
    }

    print("\n" + "=" * 96)
    print("[RESULT] L1 cross-validation best result")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 96)

    state, W, theta, g, x, hist = fit_full_l1(
        X=X,
        lam=best["lambda"],
        fit_rounds=max(args.fit_rounds, 20),
        sweep_niter=max(args.sweep_niter, 8),
        tol=args.tol,
        verbose=verbose,
    )

    summary["full_fit_E"] = count_nonzero_edges_from_dense(W)
    summary["full_fit_data_log_pseudolikelihood"] = float(zero_ising_pseudoll(X, W, theta))

    bstate, blocks = fit_sbm_for_coloring(g)
    save_edge_table(g, x, out_dir / "fig3b_l1_edges.csv")
    draw_fig3b_style(
        g=g,
        x=x,
        blocks=blocks,
        out_png=out_dir / "fig3b_l1_reconstruction.png",
        out_pdf=out_dir / "fig3b_l1_reconstruction.pdf",
    )

    np.savez_compressed(
        out_dir / "fig3b_l1_full_fit_params.npz",
        W=W,
        theta=theta,
        best_lambda=float(best["lambda"]),
        fig3d_l1_heldout_mean_total=float(best["heldout_mean_total"]),
        fig3d_l1_heldout_mean_per_entry=float(best["heldout_mean_per_entry"]),
    )
    print(f"[save] dense params -> {out_dir / 'fig3b_l1_full_fit_params.npz'}")

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[save] summary -> {out_dir / 'summary.json'}")

    print("\n完成。")
    print("你最关心的输出：summary.json 里的 fig3d_l1_heldout_mean_total，以及 fig3b_l1_reconstruction.png/.pdf")


if __name__ == "__main__":
    main()
