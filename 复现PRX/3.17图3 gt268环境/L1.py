#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 工具函数
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Pure NumPy reproduction of L1 held-out log-likelihood "
            "for the Brazilian congress zero-valued Ising model "
            "(Peixoto PRX 2025 Fig. 3d style), WITHOUT graph-tool."
        )
    )
    p.add_argument(
        "--data",
        default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz",
        help="Path to .npz or .npy containing X with shape (N, M), values in {-1,0,1}.",
    )
    p.add_argument(
        "--array-key",
        default=None,
        help="If input is .npz, optional key name for the matrix. If omitted, auto-detect first 2D array.",
    )
    p.add_argument("--outdir", default="out_fig3d_l1_heldout_pure_numpy")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds-to-run", type=int, default=1)

    p.add_argument(
        "--lambda-grid",
        default=None,
        help='Comma-separated lambda list, e.g. "8,14.2877,25,45,80,140,250".',
    )
    p.add_argument("--lambda-min", type=float, default=1.0)
    p.add_argument("--lambda-max", type=float, default=1500.0)
    p.add_argument("--lambda-num", type=int, default=31)

    # 对应 graph-tool 文档里的 tl1 默认口径，固定为 1.0
    p.add_argument("--lambda-h", type=float, default=1.0, help="L1 penalty for node biases h_i.")

    p.add_argument("--max-iter", type=int, default=150)
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--stall-rounds", type=int, default=5)
    p.add_argument("--print-every", type=int, default=10)

    p.add_argument(
        "--score-normalization",
        choices=["total", "per_sample", "per_entry"],
        default="total",
        help=(
            "Held-out score normalization. "
            "'total' = raw sum over held-out entries; "
            "'per_sample' = divide by #held-out columns; "
            "'per_entry' = divide by N * #held-out columns."
        ),
    )
    p.add_argument(
        "--plot-xscale",
        choices=["log", "linear"],
        default="log",
    )
    p.add_argument(
        "--no-warm-start",
        action="store_true",
        help="Disable warm start across lambda grid.",
    )
    p.add_argument(
        "--edge-zero-threshold",
        type=float,
        default=1e-10,
        help="Threshold for counting a weight as nonzero.",
    )
    return p.parse_args()


def ensure_outdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def parse_lambda_grid(args):
    if args.lambda_grid is not None:
        vals = [float(x.strip()) for x in args.lambda_grid.split(",") if x.strip()]
        if len(vals) == 0:
            raise ValueError("Empty --lambda-grid.")
        return np.array(vals, dtype=np.float64)
    if args.lambda_min <= 0 or args.lambda_max <= 0:
        raise ValueError("lambda-min and lambda-max must be > 0.")
    return np.geomspace(args.lambda_min, args.lambda_max, args.lambda_num).astype(np.float64)


def load_matrix(path, array_key=None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    if path.suffix == ".npy":
        X = np.load(path)
    elif path.suffix == ".npz":
        data = np.load(path, allow_pickle=False)
        if array_key is not None:
            if array_key not in data:
                raise KeyError(f"Key '{array_key}' not found in {path}. Keys: {list(data.keys())}")
            X = data[array_key]
        else:
            X = None
            for k in data.files:
                arr = data[k]
                if isinstance(arr, np.ndarray) and arr.ndim == 2:
                    X = arr
                    break
            if X is None:
                raise ValueError(f"No 2D array found in {path}. Keys: {list(data.keys())}")
    else:
        raise ValueError("Only .npy and .npz are supported.")

    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {X.shape}")

    return np.ascontiguousarray(X, dtype=np.float64)


def make_folds(M, n_folds, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(M, dtype=int)
    rng.shuffle(idx)
    folds = [np.array(a, dtype=int) for a in np.array_split(idx, n_folds)]
    return folds


def save_splits(folds, outpath):
    np.savez(outpath, **{f"fold_{i}": folds[i] for i in range(len(folds))})


def soft_threshold(x, thr):
    return np.sign(x) * np.maximum(np.abs(x) - thr, 0.0)


def estimate_spectral_norm(X, n_iter=30, seed=123):
    """
    幂迭代估计 ||X||_2
    """
    rng = np.random.default_rng(seed)
    v = rng.normal(size=X.shape[1])
    nv = np.linalg.norm(v)
    if nv == 0:
        return 0.0
    v /= nv

    for _ in range(n_iter):
        u = X @ v
        nu = np.linalg.norm(u)
        if nu == 0:
            return 0.0
        u /= nu

        v = X.T @ u
        nv = np.linalg.norm(v)
        if nv == 0:
            return 0.0
        v /= nv

    s = np.linalg.norm(X @ v)
    return float(s)


# ============================================================
# 零值 Ising pseudolikelihood
# ============================================================

def ternary_logZ_and_mean(eta):
    """
    对三值状态 s in {-1,0,1}:
        Z(eta) = 1 + exp(eta) + exp(-eta) = 1 + 2 cosh(eta)

    返回:
        logZ
        mu = E[s | eta] = (exp(eta)-exp(-eta)) / Z
    都用稳定写法。
    """
    # log(exp(eta)+exp(-eta))
    log_two_cosh = np.logaddexp(eta, -eta)
    # log(1 + exp(log_two_cosh))
    logZ = np.logaddexp(0.0, log_two_cosh)

    p_pos = np.exp(eta - logZ)
    p_neg = np.exp(-eta - logZ)
    mu = p_pos - p_neg
    return logZ, mu


def smooth_nll_only(W, h, X):
    """
    smooth part:
        f(W,h) = sum_{i,m} [ log(1+2 cosh eta_im) - x_im * eta_im ]
    其中 W 对称，diag(W)=0
    """
    eta = W @ X + h[:, None]
    logZ, _ = ternary_logZ_and_mean(eta)
    return float(np.sum(logZ - X * eta))


def smooth_nll_and_grad(W, h, X):
    """
    返回 smooth nll 以及梯度。
    对称变量下：
        grad_h_i = sum_m (mu_i^m - x_i^m)
        grad_W_ij = sum_m [ x_j(mu_i-x_i) + x_i(mu_j-x_j) ], i!=j
    用矩阵写法:
        R = mu - X
        G = R X^T + X R^T
    """
    eta = W @ X + h[:, None]
    logZ, mu = ternary_logZ_and_mean(eta)
    R = mu - X

    f = float(np.sum(logZ - X * eta))
    grad_h = np.sum(R, axis=1)

    A = R @ X.T
    grad_W = A + A.T
    np.fill_diagonal(grad_W, 0.0)
    return f, grad_W, grad_h


def penalty_value(W, h, lam, lam_h, tri):
    return float(lam * np.sum(np.abs(W[tri])) + lam_h * np.sum(np.abs(h)))


def objective_value(W, h, X, lam, lam_h, tri):
    return smooth_nll_only(W, h, X) + penalty_value(W, h, lam, lam_h, tri)


def heldout_pseudologlik(W, h, X, normalization="total"):
    eta = W @ X + h[:, None]
    logZ, _ = ternary_logZ_and_mean(eta)
    ll = float(np.sum(X * eta - logZ))

    if normalization == "total":
        return ll
    elif normalization == "per_sample":
        return ll / X.shape[1]
    elif normalization == "per_entry":
        return ll / X.size
    else:
        raise ValueError(f"Unknown normalization: {normalization}")


def count_nonzero_edges(W, tri, thr=1e-10):
    return int(np.count_nonzero(np.abs(W[tri]) > thr))


# ============================================================
# Proximal gradient / FISTA
# ============================================================

def prox_step_from_base(base_W, base_h, grad_W, grad_h, L, lam, lam_h, tri):
    """
    对唯一自由变量（上三角）做 soft-threshold，再镜像回去。
    """
    tri_vals = base_W[tri]
    tri_grad = grad_W[tri]

    new_tri = soft_threshold(tri_vals - tri_grad / L, lam / L)

    W_new = np.zeros_like(base_W)
    W_new[tri] = new_tri
    W_new[(tri[1], tri[0])] = new_tri

    if lam_h > 0:
        h_new = soft_threshold(base_h - grad_h / L, lam_h / L)
    else:
        h_new = base_h - grad_h / L

    return W_new, h_new


def line_search_prox(
    base_W,
    base_h,
    f_base,
    grad_W,
    grad_h,
    X,
    lam,
    lam_h,
    tri,
    L_init,
):
    """
    Backtracking line search on the smooth part.
    注意这里二次上界是对“唯一参数”（上三角 + h）写的。
    """
    L = float(L_init)
    base_tri = base_W[tri]
    grad_tri = grad_W[tri]

    while True:
        W_new, h_new = prox_step_from_base(base_W, base_h, grad_W, grad_h, L, lam, lam_h, tri)
        f_new = smooth_nll_only(W_new, h_new, X)

        d_tri = W_new[tri] - base_tri
        d_h = h_new - base_h

        quad = (
            f_base
            + np.dot(grad_tri, d_tri)
            + np.dot(grad_h, d_h)
            + 0.5 * L * (np.dot(d_tri, d_tri) + np.dot(d_h, d_h))
        )

        if f_new <= quad + 1e-12:
            return W_new, h_new, f_new, L

        L *= 2.0


def fit_l1_zero_ising_fista(
    X,
    lam,
    lam_h=1.0,
    max_iter=300,
    tol=1e-5,
    stall_rounds=5,
    print_every=10,
    init_W=None,
    init_h=None,
    init_L=None,
    verbose_prefix="",
):
    """
    拟合:
        min_{W=W^T, diag(W)=0, h} smooth_nll(W,h) + lam ||W||_1(offdiag) + lam_h ||h||_1
    """
    N = X.shape[0]
    tri = np.triu_indices(N, k=1)

    if init_W is None:
        W = np.zeros((N, N), dtype=np.float64)
    else:
        W = np.array(init_W, dtype=np.float64, copy=True)
        W = 0.5 * (W + W.T)
        np.fill_diagonal(W, 0.0)

    if init_h is None:
        h = np.zeros(N, dtype=np.float64)
    else:
        h = np.array(init_h, dtype=np.float64, copy=True)

    YW = W.copy()
    Yh = h.copy()
    t = 1.0

    if init_L is None:
        sigma = estimate_spectral_norm(X, n_iter=25, seed=123)
        # 保守一点的初值，后面还有 backtracking
        L = max(1.0, 4.0 * sigma * sigma + X.shape[1])
    else:
        L = float(init_L)

    obj_prev = objective_value(W, h, X, lam, lam_h, tri)
    history = [{
        "iter": 0,
        "obj": obj_prev,
        "smooth": smooth_nll_only(W, h, X),
        "edges": count_nonzero_edges(W, tri),
        "L": L,
    }]

    stall = 0

    for it in range(1, max_iter + 1):
        # 在加速点 Y 上求梯度
        fY, gW, gh = smooth_nll_and_grad(YW, Yh, X)

        W_cand, h_cand, f_cand, L = line_search_prox(
            base_W=YW,
            base_h=Yh,
            f_base=fY,
            grad_W=gW,
            grad_h=gh,
            X=X,
            lam=lam,
            lam_h=lam_h,
            tri=tri,
            L_init=L,
        )

        obj_cand = f_cand + penalty_value(W_cand, h_cand, lam, lam_h, tri)

        # monotone restart：如果目标升高，就从当前点 W,h 重启
        if obj_cand > obj_prev + 1e-12:
            t = 1.0
            YW = W.copy()
            Yh = h.copy()

            fY, gW, gh = smooth_nll_and_grad(YW, Yh, X)
            W_cand, h_cand, f_cand, L = line_search_prox(
                base_W=YW,
                base_h=Yh,
                f_base=fY,
                grad_W=gW,
                grad_h=gh,
                X=X,
                lam=lam,
                lam_h=lam_h,
                tri=tri,
                L_init=L,
            )
            obj_cand = f_cand + penalty_value(W_cand, h_cand, lam, lam_h, tri)

        rel_impr = abs(obj_prev - obj_cand) / (1.0 + abs(obj_prev))
        if rel_impr < tol:
            stall += 1
        else:
            stall = 0

        edges = count_nonzero_edges(W_cand, tri)
        history.append({
            "iter": it,
            "obj": float(obj_cand),
            "smooth": float(f_cand),
            "edges": int(edges),
            "L": float(L),
        })

        if (it == 1) or (it % print_every == 0) or (stall >= stall_rounds):
            print(
                f"{verbose_prefix}iter {it:03d}: "
                f"obj={obj_cand:.10g}  smooth={f_cand:.10g}  "
                f"E={edges}  L={L:.6g}  rel_impr={rel_impr:.3e}"
            )

        # FISTA 更新
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        beta = (t - 1.0) / t_new

        YW = W_cand + beta * (W_cand - W)
        Yh = h_cand + beta * (h_cand - h)
        YW = 0.5 * (YW + YW.T)
        np.fill_diagonal(YW, 0.0)

        W = W_cand
        h = h_cand
        t = t_new
        obj_prev = obj_cand

        if stall >= stall_rounds:
            break

    return W, h, history, L


# ============================================================
# IO / 输出
# ============================================================

def save_csv(rows, path):
    if len(rows) == 0:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows):
    if len(rows) == 0:
        return []

    lambdas = sorted(set(r["lambda"] for r in rows))
    out = []
    for lam in lambdas:
        sub = [r for r in rows if r["lambda"] == lam]
        s = np.array([r["heldout_loglik"] for r in sub], dtype=np.float64)
        e = np.array([r["num_edges"] for r in sub], dtype=np.float64)
        out.append({
            "lambda": float(lam),
            "mean_heldout_loglik": float(np.mean(s)),
            "std_heldout_loglik": float(np.std(s, ddof=0)),
            "mean_num_edges": float(np.mean(e)),
            "std_num_edges": float(np.std(e, ddof=0)),
            "n_folds": int(len(sub)),
        })
    return out


def save_aggregate_npz(rows, path):
    if len(rows) == 0:
        return
    np.savez(
        path,
        lambda_grid=np.array([r["lambda"] for r in rows], dtype=np.float64),
        mean_heldout_loglik=np.array([r["mean_heldout_loglik"] for r in rows], dtype=np.float64),
        std_heldout_loglik=np.array([r["std_heldout_loglik"] for r in rows], dtype=np.float64),
        mean_num_edges=np.array([r["mean_num_edges"] for r in rows], dtype=np.float64),
        std_num_edges=np.array([r["std_num_edges"] for r in rows], dtype=np.float64),
        n_folds=np.array([r["n_folds"] for r in rows], dtype=np.int64),
    )


def plot_curve(agg_rows, outpath, xscale="log"):
    if len(agg_rows) == 0:
        return
    lam = np.array([r["lambda"] for r in agg_rows], dtype=np.float64)
    y = np.array([r["mean_heldout_loglik"] for r in agg_rows], dtype=np.float64)

    plt.figure(figsize=(6.2, 4.2))
    plt.plot(lam, y, marker="o")
    plt.xscale(xscale)
    plt.xlabel("lambda")
    plt.ylabel("mean held-out pseudologlikelihood")
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


# ============================================================
# 主流程
# ============================================================

def main():
    args = parse_args()
    ensure_outdir(args.outdir)

    X = load_matrix(args.data, args.array_key)
    uniq = np.unique(X)
    if not np.all(np.isin(uniq, [-1.0, 0.0, 1.0])):
        print(
            "[warn] unique values are not exactly in {-1,0,1}. "
            "This script assumes the zero-valued Ising support."
        )

    N, M = X.shape
    folds = make_folds(M, args.folds, args.seed)
    max_folds = args.max_folds_to_run if args.max_folds_to_run is not None else args.folds
    max_folds = min(max_folds, args.folds)

    lambda_grid = parse_lambda_grid(args)

    print("=" * 100)
    print("[Pure NumPy L1] held-out pseudologlikelihood for zero-valued Ising")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={X.shape}, unique={uniq}")
    print(f"[out ] dir ={args.outdir}")
    print(
        f"[params] folds={args.folds}, seed={args.seed}, max_folds_to_run={max_folds}, "
        f"max_iter={args.max_iter}, tol={args.tol}, stall_rounds={args.stall_rounds}, "
        f"lambda_h={args.lambda_h}, score_normalization={args.score_normalization}, "
        f"warm_start={not args.no_warm_start}"
    )
    print(f"[lambda grid] {np.array2string(lambda_grid, precision=6, separator=', ')}")

    split_path = Path(args.outdir) / f"splits_{args.folds}fold_seed{args.seed}.npz"
    save_splits(folds, split_path)
    print(f"[save] splits -> {split_path}")

    fold_rows = []
    aggregate_rows_so_far = []

    for lam in lambda_grid:
        print("-" * 100)
        print(f"[lambda] {lam:.8g}")

        warm_W = None
        warm_h = None
        warm_L = None

        for f in range(max_folds):
            test_idx = np.sort(folds[f])
            train_idx = np.sort(np.concatenate([folds[j] for j in range(args.folds) if j != f]))

            X_train = X[:, train_idx]
            X_test = X[:, test_idx]

            prefix = f"[lambda={lam:.6g}][fold={f}] "

            W, h, hist, last_L = fit_l1_zero_ising_fista(
                X=X_train,
                lam=float(lam),
                lam_h=float(args.lambda_h),
                max_iter=args.max_iter,
                tol=args.tol,
                stall_rounds=args.stall_rounds,
                print_every=args.print_every,
                init_W=warm_W if (not args.no_warm_start) else None,
                init_h=warm_h if (not args.no_warm_start) else None,
                init_L=warm_L if (not args.no_warm_start) else None,
                verbose_prefix=prefix,
            )

            # held-out 评分
            score = heldout_pseudologlik(W, h, X_test, normalization=args.score_normalization)

            tri = np.triu_indices(N, k=1)
            num_edges = count_nonzero_edges(W, tri, thr=args.edge_zero_threshold)
            abs_w = np.abs(W[tri])
            nz = abs_w[abs_w > args.edge_zero_threshold]

            row = {
                "lambda": float(lam),
                "fold": int(f),
                "train_M": int(X_train.shape[1]),
                "test_M": int(X_test.shape[1]),
                "heldout_loglik": float(score),
                "num_edges": int(num_edges),
                "mean_abs_weight_nonzero": float(np.mean(nz)) if nz.size > 0 else 0.0,
                "max_abs_weight": float(np.max(abs_w)) if abs_w.size > 0 else 0.0,
                "final_obj": float(hist[-1]["obj"]),
                "final_smooth": float(hist[-1]["smooth"]),
                "final_iter": int(hist[-1]["iter"]),
            }
            fold_rows.append(row)

            print(
                f"[done][lambda={lam:.6g}][fold={f}] "
                f"heldout={score:.10g}  E={num_edges}  "
                f"mean|w|_nz={row['mean_abs_weight_nonzero']:.6g}  "
                f"iter={row['final_iter']}"
            )

            # 保存该 fold 最终模型，方便后续分析
            model_path = Path(args.outdir) / f"model_lambda_{lam:.10g}_fold_{f}.npz"
            np.savez(
                model_path,
                W=W,
                h=h,
                history_iter=np.array([x["iter"] for x in hist], dtype=np.int64),
                history_obj=np.array([x["obj"] for x in hist], dtype=np.float64),
                history_smooth=np.array([x["smooth"] for x in hist], dtype=np.float64),
                history_edges=np.array([x["edges"] for x in hist], dtype=np.int64),
                history_L=np.array([x["L"] for x in hist], dtype=np.float64),
                train_idx=train_idx,
                test_idx=test_idx,
            )

            if not args.no_warm_start:
                warm_W = W
                warm_h = h
                warm_L = last_L

        # 每个 lambda 完成后即时汇总
        aggregate_rows_so_far = aggregate_rows(fold_rows)
        save_csv(fold_rows, Path(args.outdir) / "fold_results.csv")
        save_csv(aggregate_rows_so_far, Path(args.outdir) / "aggregate_results.csv")
        save_aggregate_npz(aggregate_rows_so_far, Path(args.outdir) / "aggregate_results.npz")
        plot_curve(aggregate_rows_so_far, Path(args.outdir) / "heldout_curve.png", xscale=args.plot_xscale)

        this_agg = [r for r in aggregate_rows_so_far if abs(r["lambda"] - float(lam)) < 1e-15][0]
        print(
            f"[summary][lambda={lam:.6g}] "
            f"mean heldout={this_agg['mean_heldout_loglik']:.10g} "
            f"+/- {this_agg['std_heldout_loglik']:.6g}  "
            f"mean E={this_agg['mean_num_edges']:.3f}"
        )

    # 全局最优
    if len(aggregate_rows_so_far) > 0:
        scores = np.array([r["mean_heldout_loglik"] for r in aggregate_rows_so_far], dtype=np.float64)
        best_idx = int(np.argmax(scores))
        best = aggregate_rows_so_far[best_idx]

        print("=" * 100)
        print(
            f"[best] lambda={best['lambda']:.10g}  "
            f"mean heldout={best['mean_heldout_loglik']:.10g}  "
            f"std={best['std_heldout_loglik']:.6g}  "
            f"mean E={best['mean_num_edges']:.3f}"
        )
        print(f"[save] fold results      -> {Path(args.outdir) / 'fold_results.csv'}")
        print(f"[save] aggregate results -> {Path(args.outdir) / 'aggregate_results.csv'}")
        print(f"[save] aggregate npz     -> {Path(args.outdir) / 'aggregate_results.npz'}")
        print(f"[save] plot             -> {Path(args.outdir) / 'heldout_curve.png'}")


if __name__ == "__main__":
    main()