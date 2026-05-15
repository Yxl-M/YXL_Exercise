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
# IO / args
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Pure NumPy active-set implementation of L1 + CV for the zero-valued Ising model "
            "used in the Brazilian congress example of Peixoto PRX 2025. "
            "No graph-tool calls."
        )
    )
    p.add_argument("--data", default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz")
    p.add_argument("--array-key", default=None)
    p.add_argument("--outdir", default="out_l1_pure_numpy_active_set")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds-to-run", type=int, default=1)

    p.add_argument("--lambda-grid", default=None)
    p.add_argument("--lambda-min", type=float, default=1.0)
    p.add_argument("--lambda-max", type=float, default=1500.0)
    p.add_argument("--lambda-num", type=int, default=31)
    p.add_argument("--lambda-path-order", choices=["desc", "asc"], default="desc")

    p.add_argument(
        "--lambda-h-mode",
        choices=["fixed1", "equal", "fixed", "zero"],
        default="fixed1",
        help=(
            "Node-field regularization: fixed1 mimics graph-tool tl1=1 default semantics more closely; "
            "equal uses lambda_h=lambda; fixed uses --lambda-h-fixed; zero disables L1 on h."
        ),
    )
    p.add_argument("--lambda-h-fixed", type=float, default=1.0)

    # active-set / candidate search
    p.add_argument("--outer-max", type=int, default=80)
    p.add_argument("--inner-max", type=int, default=400)
    p.add_argument("--candidate-kappa", type=float, default=1.0,
                   help="Add at most ceil(kappa * N) inactive edges per outer round.")
    p.add_argument("--candidate-violation-tol", type=float, default=1e-8,
                   help="Only inactive edges with |grad|-lambda > tol are added.")
    p.add_argument("--prune-weight-thr", type=float, default=1e-10)
    p.add_argument("--prune-grad-margin", type=float, default=1e-6,
                   help="Prune active edges if |w|<thr and |grad| < lambda - margin.")

    # convergence / line search
    p.add_argument("--tol-obj", type=float, default=1e-6)
    p.add_argument("--tol-param", type=float, default=1e-6)
    p.add_argument("--stall-rounds", type=int, default=8)
    p.add_argument("--print-every", type=int, default=25)
    p.add_argument("--L-decay", type=float, default=0.5,
                   help="Try a smaller initial L for the next solve: L <- max(L*L_decay, 1e-6).")
    p.add_argument("--warm-start", action="store_true",
                   help="Warm-start only across lambdas within the same fold.")

    p.add_argument("--edge-zero-threshold", type=float, default=1e-10)
    p.add_argument("--save-models", action="store_true")
    return p.parse_args()


def ensure_outdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def load_matrix(path, array_key=None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix == ".npy":
        X = np.load(path)
    elif path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        if array_key is not None:
            if array_key not in z:
                raise KeyError(f"Key '{array_key}' not found. Keys: {list(z.files)}")
            X = z[array_key]
        else:
            X = None
            for k in z.files:
                arr = z[k]
                if isinstance(arr, np.ndarray) and arr.ndim == 2:
                    X = arr
                    break
            if X is None:
                raise ValueError(f"No 2D array found in {path}. Keys: {list(z.files)}")
    else:
        raise ValueError("Only .npy/.npz are supported.")

    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {X.shape}")
    uniq = np.unique(X)
    if not np.all(np.isin(uniq, [-1.0, 0.0, 1.0])):
        raise ValueError(f"Expected values in {{-1,0,1}}, got {uniq}")
    return np.ascontiguousarray(X)


def parse_lambda_grid(args):
    if args.lambda_grid:
        vals = [float(x.strip()) for x in args.lambda_grid.split(",") if x.strip()]
        if not vals:
            raise ValueError("Empty --lambda-grid.")
        arr = np.array(vals, dtype=np.float64)
    else:
        arr = np.geomspace(args.lambda_min, args.lambda_max, args.lambda_num).astype(np.float64)
    if args.lambda_path_order == "desc":
        return np.sort(arr)[::-1]
    return np.sort(arr)


def make_folds(M, n_folds, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(M, dtype=int)
    rng.shuffle(idx)
    return [np.array(a, dtype=int) for a in np.array_split(idx, n_folds)]


def save_splits(folds, outpath):
    np.savez(outpath, **{f"fold_{i}": fold for i, fold in enumerate(folds)})


# ============================================================
# Model / math
# ============================================================

def lambda_h_from_lambda(lam, args):
    if args.lambda_h_mode == "fixed1":
        return 1.0
    if args.lambda_h_mode == "equal":
        return float(lam)
    if args.lambda_h_mode == "fixed":
        return float(args.lambda_h_fixed)
    if args.lambda_h_mode == "zero":
        return 0.0
    raise ValueError(args.lambda_h_mode)


def ternary_logZ_mu(eta):
    # Z3 = 1 + exp(eta) + exp(-eta) = 1 + 2 cosh(eta)
    log_two_cosh = np.logaddexp(eta, -eta)
    logZ = np.logaddexp(0.0, log_two_cosh)
    p_pos = np.exp(eta - logZ)
    p_neg = np.exp(-eta - logZ)
    mu = p_pos - p_neg
    return logZ, mu


def binary_logZ(eta):
    # Z2 = exp(eta) + exp(-eta) = 2 cosh(eta)
    return np.logaddexp(eta, -eta)


def pseudoll_terms_3state(W, h, X):
    eta = W @ X + h[:, None]
    logZ, _ = ternary_logZ_mu(eta)
    return X * eta - logZ, eta


def pseudoll_terms_2state_nonzero(W, h, X):
    eta = W @ X + h[:, None]
    logZ2 = binary_logZ(eta)
    terms2 = X * eta - logZ2
    return terms2, eta


def smooth_nll_only(W, h, X):
    terms, _ = pseudoll_terms_3state(W, h, X)
    return float(-np.sum(terms))


def smooth_nll_grad(W, h, X):
    eta = W @ X + h[:, None]
    logZ, mu = ternary_logZ_mu(eta)
    R = mu - X
    A = R @ X.T
    gW = A + A.T
    np.fill_diagonal(gW, 0.0)
    gh = np.sum(R, axis=1)
    f = float(np.sum(logZ - X * eta))
    return f, gW, gh


def penalty_parts(W, h, lam, lam_h, tri):
    penJ = float(lam * np.sum(np.abs(W[tri])))
    penh = float(lam_h * np.sum(np.abs(h)))
    return penJ, penh


def objective_value(W, h, X, lam, lam_h, tri):
    smooth = smooth_nll_only(W, h, X)
    penJ, penh = penalty_parts(W, h, lam, lam_h, tri)
    return smooth + penJ + penh, smooth, penJ, penh


def estimate_spectral_norm(X, n_iter=25, seed=123):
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
    return float(np.linalg.norm(X @ v))


def soft_threshold(x, thr):
    return np.sign(x) * np.maximum(np.abs(x) - thr, 0.0)


def count_edges(W, tri, thr):
    return int(np.count_nonzero(np.abs(W[tri]) > thr))


def prox_restricted(base_W, base_h, gW, gh, support_mask, L, lam, lam_h, tri):
    Wn = np.zeros_like(base_W)
    # only update the active support on the upper triangle
    active_tri = support_mask[tri]
    base_vals = base_W[tri][active_tri]
    grad_vals = gW[tri][active_tri]
    new_vals = soft_threshold(base_vals - grad_vals / L, lam / L)

    # fill only active coordinates
    tri_i = tri[0][active_tri]
    tri_j = tri[1][active_tri]
    Wn[tri_i, tri_j] = new_vals
    Wn[tri_j, tri_i] = new_vals

    if lam_h > 0:
        hn = soft_threshold(base_h - gh / L, lam_h / L)
    else:
        hn = base_h - gh / L
    return Wn, hn


def line_search_restricted(base_W, base_h, f_base, gW, gh, X, support_mask, lam, lam_h, tri, L_init):
    L = max(float(L_init), 1e-12)
    active_tri = support_mask[tri]
    base_tri = base_W[tri][active_tri]
    gtri = gW[tri][active_tri]

    while True:
        Wn, hn = prox_restricted(base_W, base_h, gW, gh, support_mask, L, lam, lam_h, tri)
        fn = smooth_nll_only(Wn, hn, X)
        dtri = Wn[tri][active_tri] - base_tri
        dh = hn - base_h
        quad = f_base + np.dot(gtri, dtri) + np.dot(gh, dh) + 0.5 * L * (np.dot(dtri, dtri) + np.dot(dh, dh))
        if fn <= quad + 1e-12:
            return Wn, hn, fn, L
        L *= 2.0


def solve_restricted_problem(X, lam, lam_h, support_mask, args, init_W=None, init_h=None, init_L=None, prefix=""):
    N = X.shape[0]
    tri = np.triu_indices(N, k=1)

    W = np.zeros((N, N), dtype=np.float64) if init_W is None else np.array(init_W, dtype=np.float64, copy=True)
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    W[~support_mask] = 0.0

    h = np.zeros(N, dtype=np.float64) if init_h is None else np.array(init_h, dtype=np.float64, copy=True)

    YW = W.copy()
    Yh = h.copy()
    t = 1.0

    if init_L is None:
        sigma = estimate_spectral_norm(X)
        L = max(1.0, 2.5 * sigma * sigma + X.shape[1])
    else:
        L = max(float(init_L) * args.L_decay, 1e-6)

    obj_prev, smooth_prev, penJ_prev, penh_prev = objective_value(W, h, X, lam, lam_h, tri)
    stall = 0
    active_tri = support_mask[tri]
    old_tri = W[tri][active_tri].copy()
    old_h = h.copy()
    converged = False

    hist = [{
        "iter": 0,
        "obj": obj_prev,
        "smooth": smooth_prev,
        "penJ": penJ_prev,
        "penh": penh_prev,
        "L": L,
        "E": count_edges(W, tri, args.edge_zero_threshold),
    }]

    for it in range(1, args.inner_max + 1):
        fY, gW, gh = smooth_nll_grad(YW, Yh, X)
        Wn, hn, fn, L = line_search_restricted(YW, Yh, fY, gW, gh, X, support_mask, lam, lam_h, tri, L)
        penJ, penh = penalty_parts(Wn, hn, lam, lam_h, tri)
        obj = fn + penJ + penh

        # monotone restart if needed
        if obj > obj_prev + 1e-12:
            t = 1.0
            YW = W.copy()
            Yh = h.copy()
            fY, gW, gh = smooth_nll_grad(YW, Yh, X)
            Wn, hn, fn, L = line_search_restricted(YW, Yh, fY, gW, gh, X, support_mask, lam, lam_h, tri, max(L * args.L_decay, 1e-6))
            penJ, penh = penalty_parts(Wn, hn, lam, lam_h, tri)
            obj = fn + penJ + penh

        new_tri = Wn[tri][active_tri]
        dtri = new_tri - old_tri
        dh = hn - old_h
        param_rel = math.sqrt(np.dot(dtri, dtri) + np.dot(dh, dh)) / (
            1.0 + math.sqrt(np.dot(old_tri, old_tri) + np.dot(old_h, old_h))
        )
        obj_rel = abs(obj_prev - obj) / (1.0 + abs(obj_prev))

        E = count_edges(Wn, tri, args.edge_zero_threshold)
        hist.append({
            "iter": it,
            "obj": obj,
            "smooth": fn,
            "penJ": penJ,
            "penh": penh,
            "L": L,
            "E": E,
            "obj_rel": obj_rel,
            "param_rel": param_rel,
        })

        if it == 1 or it % args.print_every == 0:
            print(
                f"{prefix}inner {it:04d}: "
                f"obj={obj:.10g} smooth={fn:.10g} penJ={penJ:.10g} penh={penh:.10g} "
                f"E={E} L={L:.6g} obj_rel={obj_rel:.3e} param_rel={param_rel:.3e}"
            )

        if obj_rel < args.tol_obj and param_rel < args.tol_param:
            stall += 1
        else:
            stall = 0

        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        beta = (t - 1.0) / t_new
        YW = Wn + beta * (Wn - W)
        Yh = hn + beta * (hn - h)
        YW = 0.5 * (YW + YW.T)
        np.fill_diagonal(YW, 0.0)
        YW[~support_mask] = 0.0

        W, h = Wn, hn
        old_tri = new_tri.copy()
        old_h = hn.copy()
        t = t_new
        obj_prev = obj

        if stall >= args.stall_rounds:
            converged = True
            print(f"{prefix}restricted-converged at inner={it} with stall={stall}")
            break

    return W, h, hist, L, converged


def add_candidate_edges(W, h, X, support_mask, lam, args, tri):
    _, gW, _ = smooth_nll_grad(W, h, X)
    inactive = ~support_mask[tri]
    gtri = gW[tri]
    violation = np.abs(gtri) - lam
    cand_idx = np.where(inactive & (violation > args.candidate_violation_tol))[0]
    if cand_idx.size == 0:
        return support_mask, 0, violation, gW

    n_add = min(int(math.ceil(args.candidate_kappa * X.shape[0])), cand_idx.size)
    order = np.argsort(violation[cand_idx])[::-1][:n_add]
    chosen = cand_idx[order]

    new_support = support_mask.copy()
    ii = tri[0][chosen]
    jj = tri[1][chosen]
    new_support[ii, jj] = True
    new_support[jj, ii] = True
    np.fill_diagonal(new_support, False)
    return new_support, int(chosen.size), violation, gW


def prune_support(W, h, X, support_mask, lam, args, tri):
    _, gW, _ = smooth_nll_grad(W, h, X)
    tri_w = W[tri]
    tri_g = np.abs(gW[tri])
    active = support_mask[tri]
    prune = active & (np.abs(tri_w) <= args.prune_weight_thr) & (tri_g < max(lam - args.prune_grad_margin, 0.0))
    if not np.any(prune):
        return support_mask, 0
    new_support = support_mask.copy()
    ii = tri[0][prune]
    jj = tri[1][prune]
    new_support[ii, jj] = False
    new_support[jj, ii] = False
    return new_support, int(np.count_nonzero(prune))


def fit_l1_active_set(X_train, lam, lam_h, args, init_W=None, init_h=None, init_support=None, init_L=None, prefix=""):
    N = X_train.shape[0]
    tri = np.triu_indices(N, k=1)

    if init_support is None:
        support_mask = np.zeros((N, N), dtype=bool)
    else:
        support_mask = np.array(init_support, dtype=bool, copy=True)
        support_mask = np.triu(support_mask, 1)
        support_mask = support_mask | support_mask.T
    np.fill_diagonal(support_mask, False)

    W = np.zeros((N, N), dtype=np.float64) if init_W is None else np.array(init_W, dtype=np.float64, copy=True)
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    W[~support_mask] = 0.0

    h = np.zeros(N, dtype=np.float64) if init_h is None else np.array(init_h, dtype=np.float64, copy=True)
    last_L = init_L

    outer_hist = []
    restricted_converged = False

    for outer in range(1, args.outer_max + 1):
        print(f"{prefix}outer {outer:03d}: active_edges={int(np.count_nonzero(support_mask[tri]))}")

        W, h, hist, last_L, restricted_converged = solve_restricted_problem(
            X_train, lam, lam_h, support_mask, args,
            init_W=W, init_h=h, init_L=last_L, prefix=prefix
        )

        support_mask, n_pruned = prune_support(W, h, X_train, support_mask, lam, args, tri)
        if n_pruned > 0:
            W[~support_mask] = 0.0
            print(f"{prefix}pruned_edges={n_pruned}")

        support_mask_new, n_added, violation, gW = add_candidate_edges(W, h, X_train, support_mask, lam, args, tri)
        if n_added > 0:
            vmax = float(np.max(violation[~support_mask[tri]])) if np.any(~support_mask[tri]) else 0.0
            print(f"{prefix}added_edges={n_added} max_inactive_violation={vmax:.6g}")
        support_mask = support_mask_new

        outer_hist.append({
            "outer": outer,
            "active_edges": int(np.count_nonzero(support_mask[tri])),
            "restricted_last_iter": int(hist[-1]["iter"]),
            "restricted_obj": float(hist[-1]["obj"]),
            "n_added": int(n_added),
            "n_pruned": int(n_pruned),
            "restricted_converged": bool(restricted_converged),
        })

        # If restricted solve converged and there are no violating inactive edges, stop.
        if restricted_converged and n_added == 0:
            print(f"{prefix}active-set converged at outer={outer}")
            break

    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    W[~support_mask] = 0.0
    return W, h, support_mask, outer_hist, last_L


# ============================================================
# Scoring / reporting
# ============================================================

def explicit_metrics(W, h, X):
    terms3, eta = pseudoll_terms_3state(W, h, X)
    terms2, _ = pseudoll_terms_2state_nonzero(W, h, X)
    nz = (X != 0)
    z0 = ~nz

    out = {
        "explicit_all_3state_sum": float(np.sum(terms3)),
        "explicit_nonzero_3state_sum": float(np.sum(terms3[nz])),
        "explicit_zero_3state_sum": float(np.sum(terms3[z0])),
        "explicit_nonzero_2state_sum": float(np.sum(terms2[nz])),
        "explicit_all_3state_per_sample": float(np.sum(terms3) / X.shape[1]),
        "explicit_all_3state_per_entry": float(np.sum(terms3) / X.size),
        "explicit_nonzero_3state_per_nonzero": float(np.sum(terms3[nz]) / max(int(nz.sum()), 1)),
        "explicit_nonzero_2state_per_nonzero": float(np.sum(terms2[nz]) / max(int(nz.sum()), 1)),
    }
    return out


def save_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows):
    if not rows:
        return []
    keys_meanstd = [
        "E",
        "nnz_h",
        "explicit_all_3state_sum",
        "explicit_nonzero_3state_sum",
        "explicit_nonzero_2state_sum",
        "explicit_all_3state_per_sample",
        "explicit_all_3state_per_entry",
        "explicit_nonzero_3state_per_nonzero",
        "explicit_nonzero_2state_per_nonzero",
        "mean_abs_w_nonzero",
        "max_abs_w",
    ]
    lambdas = sorted(set(r["lambda"] for r in rows))
    agg = []
    for lam in lambdas:
        sub = [r for r in rows if r["lambda"] == lam]
        row = {"lambda": float(lam), "n_folds": int(len(sub))}
        for k in keys_meanstd:
            arr = np.array([r[k] for r in sub], dtype=np.float64)
            row[f"mean_{k}"] = float(arr.mean())
            row[f"std_{k}"] = float(arr.std(ddof=0))
        agg.append(row)
    return agg


def save_aggregate_npz(agg_rows, path):
    if not agg_rows:
        return
    np.savez(
        path,
        lambda_grid=np.array([r["lambda"] for r in agg_rows], dtype=np.float64),
        mean_explicit_all_3state_sum=np.array([r["mean_explicit_all_3state_sum"] for r in agg_rows], dtype=np.float64),
        mean_explicit_nonzero_3state_sum=np.array([r["mean_explicit_nonzero_3state_sum"] for r in agg_rows], dtype=np.float64),
        mean_explicit_nonzero_2state_sum=np.array([r["mean_explicit_nonzero_2state_sum"] for r in agg_rows], dtype=np.float64),
        mean_E=np.array([r["mean_E"] for r in agg_rows], dtype=np.float64),
        std_E=np.array([r["std_E"] for r in agg_rows], dtype=np.float64),
    )


def plot_curve(agg_rows, key, outpath):
    if not agg_rows:
        return
    lam = np.array([r["lambda"] for r in agg_rows], dtype=np.float64)
    y = np.array([r[key] for r in agg_rows], dtype=np.float64)
    plt.figure(figsize=(6.2, 4.2))
    plt.plot(lam, y, marker="o")
    plt.xscale("log")
    plt.xlabel("lambda")
    plt.ylabel(key)
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


# ============================================================
# Main CV path
# ============================================================

def main():
    args = parse_args()
    ensure_outdir(args.outdir)

    X = load_matrix(args.data, args.array_key)
    N, M = X.shape
    folds = make_folds(M, args.folds, args.seed)
    save_splits(folds, Path(args.outdir) / f"splits_{args.folds}fold_seed{args.seed}.npz")

    lambda_path = parse_lambda_grid(args)
    max_folds = args.folds if args.max_folds_to_run is None else min(args.max_folds_to_run, args.folds)

    print("=" * 120)
    print("[Pure NumPy active-set L1] zero-valued Ising + CV")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={X.shape}, unique={np.unique(X)}")
    print(f"[out ] dir ={args.outdir}")
    print(
        f"[params] folds={args.folds}, seed={args.seed}, max_folds_to_run={max_folds}, "
        f"lambda_h_mode={args.lambda_h_mode}, outer_max={args.outer_max}, inner_max={args.inner_max}, "
        f"candidate_kappa={args.candidate_kappa}, warm_start={args.warm_start}"
    )
    print(f"[lambda path] {np.array2string(lambda_path, precision=6, separator=', ')}")

    fold_rows = []
    tri = np.triu_indices(N, k=1)

    for f in range(max_folds):
        print("-" * 120)
        print(f"[fold {f}] start")
        test_idx = np.sort(folds[f])
        train_idx = np.sort(np.concatenate([folds[j] for j in range(args.folds) if j != f]))
        X_train = X[:, train_idx]
        X_test = X[:, test_idx]

        warm_W = None
        warm_h = None
        warm_support = None
        warm_L = None

        for lam in lambda_path:
            lam_h = lambda_h_from_lambda(lam, args)
            prefix = f"[fold={f}][lambda={lam:.6g}] "

            W, h, support_mask, outer_hist, warm_L = fit_l1_active_set(
                X_train,
                lam=float(lam),
                lam_h=float(lam_h),
                args=args,
                init_W=warm_W if args.warm_start else None,
                init_h=warm_h if args.warm_start else None,
                init_support=warm_support if args.warm_start else None,
                init_L=warm_L if args.warm_start else None,
                prefix=prefix,
            )

            metrics = explicit_metrics(W, h, X_test)
            E = count_edges(W, tri, args.edge_zero_threshold)
            abs_w = np.abs(W[tri])
            nz_w = abs_w[abs_w > args.edge_zero_threshold]
            nnz_h = int(np.count_nonzero(np.abs(h) > args.edge_zero_threshold))

            row = {
                "fold": int(f),
                "lambda": float(lam),
                "lambda_h": float(lam_h),
                "train_M": int(X_train.shape[1]),
                "test_M": int(X_test.shape[1]),
                "E": int(E),
                "nnz_h": int(nnz_h),
                "mean_abs_w_nonzero": float(nz_w.mean()) if nz_w.size else 0.0,
                "max_abs_w": float(abs_w.max()) if abs_w.size else 0.0,
                **metrics,
            }
            fold_rows.append(row)

            print(
                f"[done][fold={f}][lambda={lam:.6g}] "
                f"E={row['E']} nnz_h={row['nnz_h']} "
                f"explicit_all_3state_sum={row['explicit_all_3state_sum']:.3f} "
                f"explicit_nonzero_3state_sum={row['explicit_nonzero_3state_sum']:.3f} "
                f"explicit_nonzero_2state_sum={row['explicit_nonzero_2state_sum']:.3f}"
            )

            if args.save_models:
                np.savez(
                    Path(args.outdir) / f"model_fold{f}_lambda_{lam:.10g}.npz",
                    W=W,
                    h=h,
                    support_mask=support_mask,
                    train_idx=train_idx,
                    test_idx=test_idx,
                )

            if args.warm_start:
                warm_W = W
                warm_h = h
                warm_support = support_mask

        agg_rows = aggregate_rows(fold_rows)
        save_csv(fold_rows, Path(args.outdir) / "fold_results.csv")
        save_csv(agg_rows, Path(args.outdir) / "aggregate_results.csv")
        save_aggregate_npz(agg_rows, Path(args.outdir) / "aggregate_results.npz")
        plot_curve(agg_rows, "mean_explicit_all_3state_sum", Path(args.outdir) / "mean_explicit_all_3state_sum.png")
        plot_curve(agg_rows, "mean_explicit_nonzero_3state_sum", Path(args.outdir) / "mean_explicit_nonzero_3state_sum.png")
        plot_curve(agg_rows, "mean_explicit_nonzero_2state_sum", Path(args.outdir) / "mean_explicit_nonzero_2state_sum.png")
        plot_curve(agg_rows, "mean_E", Path(args.outdir) / "mean_E.png")

    agg_rows = aggregate_rows(fold_rows)
    print("=" * 120)
    for row in agg_rows:
        print(
            f"[summary][lambda={row['lambda']:.6g}] "
            f"mean_E={row['mean_E']:.1f} +/- {row['std_E']:.1f} "
            f"explicit_all_3state_sum={row['mean_explicit_all_3state_sum']:.3f} +/- {row['std_explicit_all_3state_sum']:.3f} "
            f"explicit_nonzero_3state_sum={row['mean_explicit_nonzero_3state_sum']:.3f} +/- {row['std_explicit_nonzero_3state_sum']:.3f} "
            f"explicit_nonzero_2state_sum={row['mean_explicit_nonzero_2state_sum']:.3f} +/- {row['std_explicit_nonzero_2state_sum']:.3f}"
        )

    if agg_rows:
        best_idx = int(np.argmax(np.array([r["mean_explicit_all_3state_sum"] for r in agg_rows], dtype=np.float64)))
        best = agg_rows[best_idx]
        print("-" * 120)
        print(
            f"[best][by explicit_all_3state_sum] lambda={best['lambda']:.10g} "
            f"mean_E={best['mean_E']:.1f} "
            f"explicit_all_3state_sum={best['mean_explicit_all_3state_sum']:.6f} "
            f"explicit_nonzero_3state_sum={best['mean_explicit_nonzero_3state_sum']:.6f} "
            f"explicit_nonzero_2state_sum={best['mean_explicit_nonzero_2state_sum']:.6f}"
        )


if __name__ == "__main__":
    main()
