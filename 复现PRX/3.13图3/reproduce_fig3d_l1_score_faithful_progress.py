#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import argparse
import sys
import time
import math
import numpy as np
from scipy.sparse import coo_matrix
import graph_tool.all as gt
from typing import Optional

# Make stdout line-buffered in IDE consoles (e.g., PyCharm) so progress prints appear immediately.
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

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
    p.add_argument("--progress-every", type=int, default=1,
                   help="Print MCMC progress every this many outer rounds (0 disables).")
    p.add_argument("--fold-banner", action="store_true",
                   help="Print a banner at the start of each fold (helps show the code is running).")
    p.add_argument(
        "--lambda-grid",
        type=str,
        default="8,14.2877,25,45,140",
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
        default="out_fig3d_l1_score_faithful",
        help="Directory to save intermediate and final results.",
    )
    p.add_argument(
        "--score-mode",
        type=str,
        default="total_all_ln",
        choices=[
            "total_all_ln",
            "total_nonzero_ln",
            "total_all_log10",
            "mean_per_entry_all_ln",
            "mean_per_entry_nonzero_ln",
        ],
        help=(
            "Which held-out score to maximize when selecting lambda. "
            "'total_all_ln' matches Eq.(10) in the paper with natural logs over all entries; "
            "'total_nonzero_ln' excludes X==0 entries (useful if you treat 0 as missing); "
            "'total_all_log10' uses log base 10; "
            "'mean_per_entry_*' normalizes by the number of scored entries."
        ),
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
def zero_valued_pseudoll(X: np.ndarray, W, theta: np.ndarray, *, nonzero_only: bool = False, log_base: str = "e") -> float:
    """Compute the (pseudo) log-likelihood for the zero-valued Ising model.
    Paper Appendix A: for x in {-1,0,1}, the single-node conditional is
        exp(x_i h_i) / (1 + 2 cosh(h_i)),
    where h_i = sum_j W_ij x_j + theta_i.
    Parameters
    ----------
    nonzero_only:
        If True, entries where X==0 are ignored (treating them as missing/inactive).
        This is NOT the default in the paper, but it is handy to diagnose scaling differences.
    log_base:
        "e" (natural log) or "10" (base-10 log). The paper writes "log"; natural log is the usual default.
    """
    H = W @ X
    H = H + theta[:, None]
    if nonzero_only:
        mask = (X != 0)
        # Only count terms where X != 0
        ll = np.sum((X * H - np.log1p(2.0 * np.cosh(H)))[mask])
        denom = int(mask.sum())
        if denom <= 0:
            return float("nan")
    else:
        ll = np.sum(X * H - np.log1p(2.0 * np.cosh(H)))
        denom = int(X.size)
    ll = float(ll)
    if log_base == "10":
        ll /= math.log(10.0)
    return ll
def fit_l1_state(X_train: np.ndarray,
                 lam: float,
                 max_outer_rounds: int,
                 sweep_niter: int,
                 conv_abs_delta: float,
                 stall_rounds: int,
                 threads: int,
                 seed: int,
                 progress_every: int = 1,
                 fold_id: Optional[int] = None):
    gt.openmp_set_num_threads(threads)
    gt.seed_rng(seed)
    state = gt.PseudoIsingBlockState(
        X_train,
        has_zero=True,          # votes are in {-1,0,1}
        directed=False,
        self_loops=False,
        nested=False,
        # IMPORTANT: For L1 baseline we DO NOT regularize theta (node fields),
        # only the edge weights W (paper Eq. (7)-(10)).
        entropy_args=dict(
            sbm=False,           # no SBM prior for the L1 baseline
            xdist=False,         # continuous L1 on weights (xl1) instead of MDL quantized xdist
            tdist=[False],       # no MDL prior for theta; treat theta as free parameters
            xl1=float(lam),      # L1 strength for edge weights
            tl1=[0.0],           # NO L1 on theta
            active=True,         # keep default behaviour for has_zero (graph-tool handles it consistently)
        ),
    )
    # Freeze the entropy defaults in the state (so later calls use the same settings).
    state.update_entropy_args(
        sbm=False,
        xdist=False,
        tdist=[False],
        xl1=float(lam),
        tl1=[0.0],
        active=True,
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
            xvals=1.0,
            tvals=1.0,
            theta_mcmc_args=dict(deterministic=True, sequential=True, parallel=True),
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
        if progress_every and (outer == 1 or outer % progress_every == 0):
            tag = f"fold={fold_id} " if fold_id is not None else ""
            print(f"    [fit] {tag}outer={outer:02d} dS={float(dS): .4g} moves={int(nmoves)} E={int(state.get_graph().num_edges())}", flush=True)
        
        if abs(dS) < conv_abs_delta:
            small += 1
            if small >= stall_rounds:
                break
        # end for
        else:
            small = 0
    if progress_every:
        tag = f"fold={fold_id} " if fold_id is not None else ""
        if history:
            last = history[-1]
            print(f"    [fit done] {tag}rounds={len(history)} last|dS|={abs(last[1]):.4g} E={last[3]}", flush=True)
        else:
            print(f"    [fit done] {tag}rounds=0", flush=True)
    return state, history
def evaluate_lambda(X: np.ndarray, folds, lam: float, args):
    N, M = X.shape
    fold_rows = []
    total_ll = 0.0
    print("-" * 100, flush=True)
    print(f"[lambda] {lam:.6g}", flush=True)
    for k, (train_idx, test_idx) in enumerate(folds, start=1):
        if args.fold_banner:
            print(f"  [fold {k}/{args.folds}] start (lambda={lam:.6g})", flush=True)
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
            progress_every=args.progress_every,
            fold_id=k,
        )
        W, theta, E = state_to_sparse_W_and_theta(state, N)
        # Held-out scores (different conventions to diagnose scaling mismatches)
        ll_all_ln = zero_valued_pseudoll(X_test, W, theta, nonzero_only=False, log_base="e")
        ll_nz_ln = zero_valued_pseudoll(X_test, W, theta, nonzero_only=True, log_base="e")
        ll_all_log10 = zero_valued_pseudoll(X_test, W, theta, nonzero_only=False, log_base="10")
        denom_all = float(X_test.size)
        denom_nz = float((X_test != 0).sum())
        # Choose which score to maximize when selecting lambda
        if args.score_mode == "total_all_ln":
            score = ll_all_ln
        elif args.score_mode == "total_nonzero_ln":
            score = ll_nz_ln
        elif args.score_mode == "total_all_log10":
            score = ll_all_log10
        elif args.score_mode == "mean_per_entry_all_ln":
            score = ll_all_ln / denom_all
        elif args.score_mode == "mean_per_entry_nonzero_ln":
            score = ll_nz_ln / denom_nz if denom_nz > 0 else float("nan")
        else:
            raise ValueError(f"Unknown score_mode: {args.score_mode}")
        total_ll += score
        fold_rows.append(
            dict(
                fold=k,
                lambda_=lam,
                train_M=int(X_train.shape[1]),
                test_M=int(X_test.shape[1]),
                # Store all conventions for later analysis
                heldout_total_all_ln=float(ll_all_ln),
                heldout_total_nonzero_ln=float(ll_nz_ln),
                heldout_total_all_log10=float(ll_all_log10),
                heldout_score=float(score),
                inferred_edges=E,
                theta_std=float(np.std(theta)),
                theta_min=float(np.min(theta)),
                theta_max=float(np.max(theta)),
                last_abs_dS=float(abs(hist[-1][1])) if hist else math.nan,
                rounds_run=len(hist),
            )
        )
        print(
            f"  [fold {k}/{args.folds}] trainM={X_train.shape[1]} testM={X_test.shape[1]} "
            f"score={score:.3f} (all_ln={ll_all_ln:.3f}, nz_ln={ll_nz_ln:.3f}) "
            f"E={E} theta_std={np.std(theta):.4g} rounds={len(hist)}"
        )
    mean_ll = total_ll / len(folds)
    mean_E = float(np.mean([r["inferred_edges"] for r in fold_rows]))
    print(f"[lambda done] lambda={lam:.6g}  mean held-out score({args.score_mode}) = {mean_ll:.6f}  mean E = {mean_E:.1f}", flush=True)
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
    print("=" * 100, flush=True)
    print("[Fig.3d L1] fivefold held-out log-likelihood on Brazilian congress votes", flush=True)
    print(f"[data] path={args.data}", flush=True)
    print(f"[data] X.shape={X.shape}, unique={np.unique(X)}", flush=True)
    print(
        f"[params] folds={args.folds}, seed={args.seed}, threads={args.threads}, "
        f"max_outer_rounds={args.max_outer_rounds}, sweep_niter={args.sweep_niter}, "
        f"conv_abs_delta={args.conv_abs_delta}, stall_rounds={args.stall_rounds}"
    )
    coarse_grid = parse_lambda_grid(args.lambda_grid)
    print(f"[coarse lambda grid] {coarse_grid}", flush=True)
    folds = make_column_folds(M, args.folds, args.seed)
    split_path = os.path.join(args.out_dir, f"splits_{args.folds}fold_seed{args.seed}.npz")
    np.savez(
        split_path,
        train=np.array([np.asarray(tr, dtype=np.int32) for tr, _ in folds], dtype=object),
        test=np.array([np.asarray(te, dtype=np.int32) for _, te in folds], dtype=object),
    )
    print(f"[save] splits -> {split_path}", flush=True)
    all_results = []
    coarse_scores = []
    for lam in coarse_grid:
        mean_ll, fold_rows = evaluate_lambda(X, folds, lam, args)
        coarse_scores.append(mean_ll)
        all_results.extend(fold_rows)
    refined_grid = refine_grid(coarse_grid, coarse_scores, args.refine_points)
    if refined_grid:
        print("=" * 100, flush=True)
        print(f"[refine lambda grid] {refined_grid}", flush=True)
        for lam in refined_grid:
            mean_ll, fold_rows = evaluate_lambda(X, folds, lam, args)
            all_results.extend(fold_rows)
    # Aggregate results by lambda
    lambdas = sorted(set(float(r["lambda_"]) for r in all_results))
    summary = []
    for lam in lambdas:
        rows = [r for r in all_results if abs(r["lambda_"] - lam) < 1e-12]
        mean_ll = float(np.mean([r["heldout_score"] for r in rows]))
        std_ll = float(np.std([r["heldout_score"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0
        mean_E = float(np.mean([r["inferred_edges"] for r in rows]))
        summary.append((lam, mean_ll, std_ll, mean_E))
    summary.sort(key=lambda z: z[1], reverse=True)
    txt_path = os.path.join(args.out_dir, "summary.txt")
    csv_path = os.path.join(args.out_dir, "per_fold_results.csv")
    npz_path = os.path.join(args.out_dir, "results_summary.npz")
    with open(csv_path, "w", encoding="utf-8") as f:
        header = [
            "fold",
            "lambda",
            "train_M",
            "test_M",
            "score_mode",
            "heldout_score",
            "heldout_total_all_ln",
            "heldout_total_nonzero_ln",
            "heldout_total_all_log10",
            "inferred_edges",
            "theta_std",
            "theta_min",
            "theta_max",
            "last_abs_dS",
            "rounds_run",
        ]
        f.write(",".join(header) + "\n")
        for r in all_results:
            f.write(
                f"{r['fold']},{r['lambda_']:.12g},{r['train_M']},{r['test_M']},"
                f"{args.score_mode},"
                f"{r['heldout_score']:.12f},"
                f"{r['heldout_total_all_ln']:.12f},"
                f"{r['heldout_total_nonzero_ln']:.12f},"
                f"{r['heldout_total_all_log10']:.12f},"
                f"{r['inferred_edges']},"
                f"{r['theta_std']:.12g},{r['theta_min']:.12g},{r['theta_max']:.12g},"
                f"{r['last_abs_dS']:.12g},{r['rounds_run']}\n"
            )
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Fig.3d L1 cross-validation summary\n")
        f.write(f"data={args.data}\n")
        f.write(f"shape={X.shape}\n")
        f.write(f"folds={args.folds}, seed={args.seed}\n")
        f.write(f"score_mode={args.score_mode}\n\n")
        f.write("lambda\tmean_heldout_score\tstd_heldout_score\tmean_edges\n")
        for lam, mean_ll, std_ll, mean_E in summary:
            f.write(f"{lam:.12g}\t{mean_ll:.12f}\t{std_ll:.12f}\t{mean_E:.3f}\n")
        best = summary[0]
        f.write("\n")
        f.write(f"BEST lambda = {best[0]:.12g}\n")
        f.write(f"BEST mean held-out score = {best[1]:.12f}\n")
        f.write(f"BEST std over folds = {best[2]:.12f}\n")
        f.write(f"BEST mean number of inferred edges = {best[3]:.3f}\n")
    np.savez(
        npz_path,
        lambdas=np.array([x[0] for x in summary], dtype=float),
        mean_heldout_score=np.array([x[1] for x in summary], dtype=float),
        std_heldout_score=np.array([x[2] for x in summary], dtype=float),
        mean_edges=np.array([x[3] for x in summary], dtype=float),
    )
    best = summary[0]
    print("=" * 100, flush=True)
    print(f"[best] lambda = {best[0]:.6g}", flush=True)
    print(f"[best] mean held-out score = {best[1]:.6f}", flush=True)
    print(f"[best] std over folds = {best[2]:.6f}", flush=True)
    print(f"[best] mean inferred edges = {best[3]:.3f}", flush=True)
    print(f"[save] {txt_path}", flush=True)
    print(f"[save] {csv_path}", flush=True)
    print(f"[save] {npz_path}", flush=True)
if __name__ == "__main__":
    main()