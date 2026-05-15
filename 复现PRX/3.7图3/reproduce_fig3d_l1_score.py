#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import math
import numpy as np
from scipy.sparse import coo_matrix

import graph_tool.all as gt


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Reproduce the L1 mean held-out log-likelihood in Fig. 3(d) of Peixoto PRX 2025 "
            "for the Brazilian congress votes data."
        )
    )
    p.add_argument(
        "--data",
        default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz",
        help="Path to votes_2007_2010_cleaned_N623_M619.npz",
    )
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--max-outer-rounds", type=int, default=50)
    p.add_argument("--sweep-niter", type=int, default=8)
    p.add_argument("--conv-abs-delta", type=float, default=1e-3)
    p.add_argument("--stall-rounds", type=int, default=2)
    p.add_argument(
        "--lambda-grid",
        type=str,
        default="8,14.2877,25,45,80,140,250",
        help="Comma-separated coarse lambda grid. Example: 8,14.2877,25,45,80,140,250",
    )
    p.add_argument(
        "--refine-points",
        type=int,
        default=5,
        help="How many extra geometric points to add between the neighbors around the best coarse lambda.",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="out_fig3d_l1_score",
        help="Directory to save intermediate and final results.",
    )
    return p.parse_args()


def parse_lambda_grid(s: str):
    vals = [float(x.strip()) for x in s.split(",") if x.strip()]
    vals = sorted(set(vals))
    if len(vals) < 2:
        raise ValueError("lambda grid must contain at least two values")
    return vals


def make_column_folds(M: int, K: int, seed: int):
    # Paper Eq. (2) treats each column/sample x_m as one i.i.d. sample.
    # Therefore CV must split voting sessions (columns), not matrix entries.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    chunks = np.array_split(perm, K)
    folds = []
    all_idx = np.arange(M)
    for test_idx in chunks:
        test_idx = np.sort(np.asarray(test_idx, dtype=int))
        train_mask = np.ones(M, dtype=bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask]
        folds.append((train_idx, test_idx))
    return folds


def vp_to_numpy_1d(vp, N: int):
    # graph-tool property maps sometimes expose .a, sometimes values need explicit iteration.
    if hasattr(vp, "a"):
        arr = np.asarray(vp.a)
        if arr.ndim == 1 and arr.shape[0] == N:
            return arr.astype(float, copy=False)
        if arr.ndim == 2 and arr.shape[0] == N:
            return arr[:, 0].astype(float, copy=False)
    out = np.empty(N, dtype=float)
    for i in range(N):
        val = vp[i]
        if isinstance(val, (list, tuple, np.ndarray)):
            out[i] = float(val[0])
        else:
            try:
                out[i] = float(val[0])
            except Exception:
                out[i] = float(val)
    return out



def state_to_sparse_W_and_theta(state, N: int):
    g = state.get_graph()
    x = state.get_x()
    rows = []
    cols = []
    vals = []
    for e in g.edges():
        u = int(e.source())
        v = int(e.target())
        w = float(x[e])
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([w, w])
    W = coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
    theta = vp_to_numpy_1d(state.get_theta(), N)
    return W, theta, int(g.num_edges())



def zero_valued_pseudoll(X: np.ndarray, W, theta: np.ndarray) -> float:
    # Appendix A of the paper: for x in {-1,0,1}, the single-node conditional is
    # exp(x_i h_i) / (1 + 2 cosh(h_i)), where h_i = sum_j W_ij x_j + theta_i.
    H = W @ X
    H = H + theta[:, None]
    ll = np.sum(X * H - np.log1p(2.0 * np.cosh(H)))
    return float(ll)



def fit_l1_state(X_train: np.ndarray,
                 lam: float,
                 max_outer_rounds: int,
                 sweep_niter: int,
                 conv_abs_delta: float,
                 stall_rounds: int,
                 threads: int,
                 seed: int):
    gt.openmp_set_num_threads(threads)
    gt.seed_rng(seed)

    state = gt.PseudoIsingBlockState(
        X_train,
        has_zero=True,
        directed=False,
        self_loops=False,
        nested=False,
        disable_xdist=True,
        disable_tdist=True,
        entropy_args=dict(
            sbm=False,
            xdist=False,
            tdist=[False],
            xl1=float(lam),
            tl1=[1.0],
        ),
    )
    state.update_entropy_args(
        sbm=False,
        xdist=False,
        tdist=[False],
        xl1=float(lam),
        tl1=[1.0],
    )

    history = []
    small = 0
    for outer in range(1, max_outer_rounds + 1):
        ret = state.mcmc_sweep(
            beta=np.inf,
            niter=sweep_niter,
            k=1,
            edge=1.0,
            edge_swap=1.0,
            edge_multiflip=0.0,
            theta=1.0,
            theta_multiflip=0.0,
            sbm=0.0,
            xvals=0.0,
            tvals=0.0,
            verbose=False,
        )

        # 兼容 graph-tool 不同 API / 绑定返回格式
        if isinstance(ret, tuple):
            if len(ret) == 2:
                dS, nmoves = ret
                nattempts = math.nan
            elif len(ret) >= 3:
                dS, nattempts, nmoves = ret[:3]
            else:
                raise RuntimeError(f"Unexpected mcmc_sweep() return tuple: {ret!r}")
        else:
            raise RuntimeError(f"Unexpected mcmc_sweep() return value: {ret!r}")

        history.append((outer, float(dS), int(nmoves), int(state.get_graph().num_edges())))
        if abs(dS) < conv_abs_delta:
            small += 1
            if small >= stall_rounds:
                break
        else:
            small = 0
    return state, history



def evaluate_lambda(X: np.ndarray, folds, lam: float, args):
    N, M = X.shape
    fold_rows = []
    total_ll = 0.0

    print("-" * 100)
    print(f"[lambda] {lam:.6g}")

    for k, (train_idx, test_idx) in enumerate(folds, start=1):
        X_train = X[:, train_idx]
        X_test = X[:, test_idx]

        state, hist = fit_l1_state(
            X_train,
            lam=lam,
            max_outer_rounds=args.max_outer_rounds,
            sweep_niter=args.sweep_niter,
            conv_abs_delta=args.conv_abs_delta,
            stall_rounds=args.stall_rounds,
            threads=args.threads,
            seed=args.seed + 1000 * k + int(round(10 * lam)),
        )
        W, theta, E = state_to_sparse_W_and_theta(state, N)
        ll = zero_valued_pseudoll(X_test, W, theta)
        total_ll += ll
        fold_rows.append(
            dict(
                fold=k,
                lambda_=lam,
                train_M=int(X_train.shape[1]),
                test_M=int(X_test.shape[1]),
                heldout_loglik=float(ll),
                inferred_edges=E,
                last_abs_dS=float(abs(hist[-1][1])) if hist else math.nan,
                rounds_run=len(hist),
            )
        )
        print(
            f"  [fold {k}/{args.folds}] trainM={X_train.shape[1]} testM={X_test.shape[1]} "
            f"ll={ll:.3f} E={E} rounds={len(hist)}"
        )

    mean_ll = total_ll / len(folds)
    mean_E = float(np.mean([r["inferred_edges"] for r in fold_rows]))
    print(f"[lambda done] lambda={lam:.6g}  mean held-out loglik = {mean_ll:.6f}  mean E = {mean_E:.1f}")
    return mean_ll, fold_rows



def refine_grid(coarse_grid, coarse_scores, n_refine):
    if n_refine <= 0:
        return []
    best_i = int(np.argmax(coarse_scores))
    if best_i == 0:
        left, right = coarse_grid[0], coarse_grid[1]
    elif best_i == len(coarse_grid) - 1:
        left, right = coarse_grid[-2], coarse_grid[-1]
    else:
        left, right = coarse_grid[best_i - 1], coarse_grid[best_i + 1]
    refined = np.geomspace(left, right, n_refine + 2)[1:-1]
    return [float(x) for x in refined if x not in coarse_grid]



def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    gt.openmp_set_num_threads(args.threads)
    gt.seed_rng(args.seed)

    data = np.load(args.data, allow_pickle=True)
    X = np.asarray(data["X"], dtype=np.int8)
    N, M = X.shape

    print("=" * 100)
    print("[Fig.3d L1] fivefold held-out log-likelihood on Brazilian congress votes")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={X.shape}, unique={np.unique(X)}")
    print(
        f"[params] folds={args.folds}, seed={args.seed}, threads={args.threads}, "
        f"max_outer_rounds={args.max_outer_rounds}, sweep_niter={args.sweep_niter}, "
        f"conv_abs_delta={args.conv_abs_delta}, stall_rounds={args.stall_rounds}"
    )
    coarse_grid = parse_lambda_grid(args.lambda_grid)
    print(f"[coarse lambda grid] {coarse_grid}")

    folds = make_column_folds(M, args.folds, args.seed)
    split_path = os.path.join(args.out_dir, f"splits_{args.folds}fold_seed{args.seed}.npz")
    np.savez(
        split_path,
        train=np.array([np.asarray(tr, dtype=np.int32) for tr, _ in folds], dtype=object),
        test=np.array([np.asarray(te, dtype=np.int32) for _, te in folds], dtype=object),
    )
    print(f"[save] splits -> {split_path}")

    all_results = []
    coarse_scores = []
    for lam in coarse_grid:
        mean_ll, fold_rows = evaluate_lambda(X, folds, lam, args)
        coarse_scores.append(mean_ll)
        all_results.extend(fold_rows)

    refined_grid = refine_grid(coarse_grid, coarse_scores, args.refine_points)
    if refined_grid:
        print("=" * 100)
        print(f"[refine lambda grid] {refined_grid}")
        for lam in refined_grid:
            mean_ll, fold_rows = evaluate_lambda(X, folds, lam, args)
            all_results.extend(fold_rows)

    # Aggregate results by lambda
    lambdas = sorted(set(float(r["lambda_"]) for r in all_results))
    summary = []
    for lam in lambdas:
        rows = [r for r in all_results if abs(r["lambda_"] - lam) < 1e-12]
        mean_ll = float(np.mean([r["heldout_loglik"] for r in rows]))
        std_ll = float(np.std([r["heldout_loglik"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0
        mean_E = float(np.mean([r["inferred_edges"] for r in rows]))
        summary.append((lam, mean_ll, std_ll, mean_E))
    summary.sort(key=lambda z: z[1], reverse=True)

    txt_path = os.path.join(args.out_dir, "summary.txt")
    csv_path = os.path.join(args.out_dir, "per_fold_results.csv")
    npz_path = os.path.join(args.out_dir, "results_summary.npz")

    with open(csv_path, "w", encoding="utf-8") as f:
        header = [
            "fold", "lambda", "train_M", "test_M", "heldout_loglik", "inferred_edges", "last_abs_dS", "rounds_run"
        ]
        f.write(",".join(header) + "\n")
        for r in all_results:
            f.write(
                f"{r['fold']},{r['lambda_']:.12g},{r['train_M']},{r['test_M']},"
                f"{r['heldout_loglik']:.12f},{r['inferred_edges']},{r['last_abs_dS']:.12g},{r['rounds_run']}\n"
            )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Fig.3d L1 cross-validation summary\n")
        f.write(f"data={args.data}\n")
        f.write(f"shape={X.shape}\n")
        f.write(f"folds={args.folds}, seed={args.seed}\n\n")
        f.write("lambda\tmean_heldout_loglik\tstd_heldout_loglik\tmean_edges\n")
        for lam, mean_ll, std_ll, mean_E in summary:
            f.write(f"{lam:.12g}\t{mean_ll:.12f}\t{std_ll:.12f}\t{mean_E:.3f}\n")
        best = summary[0]
        f.write("\n")
        f.write(f"BEST lambda = {best[0]:.12g}\n")
        f.write(f"BEST mean held-out log-likelihood = {best[1]:.12f}\n")
        f.write(f"BEST std over folds = {best[2]:.12f}\n")
        f.write(f"BEST mean number of inferred edges = {best[3]:.3f}\n")

    np.savez(
        npz_path,
        lambdas=np.array([x[0] for x in summary], dtype=float),
        mean_heldout_loglik=np.array([x[1] for x in summary], dtype=float),
        std_heldout_loglik=np.array([x[2] for x in summary], dtype=float),
        mean_edges=np.array([x[3] for x in summary], dtype=float),
    )

    best = summary[0]
    print("=" * 100)
    print(f"[best] lambda = {best[0]:.6g}")
    print(f"[best] mean held-out log-likelihood = {best[1]:.6f}")
    print(f"[best] std over folds = {best[2]:.6f}")
    print(f"[best] mean inferred edges = {best[3]:.3f}")
    print(f"[save] {txt_path}")
    print(f"[save] {csv_path}")
    print(f"[save] {npz_path}")


if __name__ == "__main__":
    main()
