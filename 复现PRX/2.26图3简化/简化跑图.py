#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FAST TREND PREVIEW (robust) for PRX Fig.3 (Brazil votes)
- Designed to NOT crash on common dtype/shape pitfalls.
- Works around graph-tool 2.98 bug: PseudoIsingBlockState.get_S() fails when has_zero=True
  -> We compute the same objective via entropy() with properly typed tdist/tl1 lists.

Outputs (always, even if some optional step fails):
  out_fig3/run_*/summary.json
  out_fig3/run_*/run.log
  out_fig3/run_*/mdl_sbm_full.{gt,npz}
  out_fig3/run_*/cv_mdl_sbm.npy, cv_mdl_nosbm.npy (if CV succeeded)
  out_fig3/run_*/l1_* (if L1 succeeded)
  out_fig3/run_*/fig3c_weights.png, fig3d_heldout.png (if plotting succeeded)

This is a "trend preview" version:
- Fewer CV folds, fewer lambda candidates, fewer MCMC rounds.
- You can later switch to "accurate" mode by increasing params.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import sys
import json
import time
import platform
import hashlib
import traceback
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import graph_tool.all as gt


# =========================
# 只需要改这里（PyCharm 直接运行）
# =========================
DATA_PATH = "/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/图3/synthenic-brazil_votes_N623_M619.npz"
OUT_BASE_DIR = "out_fig3"
RUN_NAME = None
SEED = 1

# --- 趋势预览参数（尽量快 & 不崩）
KFOLDS = 3                  # 2更快；3更稳一点
L1_LAMBDAS = np.array([1, 3, 10, 30, 100, 300, 1000], dtype=float)
L1_THETA = False            # 预览建议 False

MCMC_NITER = 3              # 每轮 sweep 内部迭代次数：越大越慢
MAX_ROUNDS_FULL = 30        # full fit 最大轮次
MAX_ROUNDS_CV   = 20        # CV fit 最大轮次
TOL_FULL = 1e-2             # 收敛阈值：越大越快
TOL_CV   = 2e-2

# 绘图很耗时：预览建议关掉网络图，只画(c)(d)
DRAW_NETWORKS = False
FAST_LAYOUT = True          # 若画网络图：True=random_layout快；False=sfdp更像论文但慢
# =========================


# ---------- utilities ----------
def seed_everything(seed: int):
    np.random.seed(seed)
    try:
        gt.seed_rng(seed)
    except Exception:
        pass


def now_string():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


class Tee:
    """Print to console + file."""
    def __init__(self, filepath):
        self.file = open(filepath, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def hash_config(d: dict):
    s = json.dumps(d, sort_keys=True, ensure_ascii=False, default=_json_default).encode("utf-8")
    return hashlib.sha256(s).hexdigest()[:12]


def level0_bstate(bstate):
    return bstate.levels[0] if hasattr(bstate, "levels") else bstate


def load_votes_npz(path):
    dat = np.load(path, allow_pickle=True)
    if "X" in dat:
        X = dat["X"]
    else:
        # fallback: first 2D array
        cand = None
        for k in dat.files:
            arr = dat[k]
            if isinstance(arr, np.ndarray) and arr.ndim == 2:
                cand = k
                break
        if cand is None:
            raise KeyError(f"Cannot find 2D matrix in {path}, keys={dat.files}")
        X = dat[cand]
        print(f"[warn] key 'X' not found; using '{cand}' as votes matrix.")

    X = X.astype(np.int16)
    # sanity check
    u = np.unique(X)
    if not np.all(np.isin(u, [-1, 0, 1])):
        print(f"[warn] X has values outside -1/0/1: {u[:20]} ... (will keep as-is)")
    return X


def get_E_B(state):
    """Return (E, B_total, B_occ) for MDL+SBM state."""
    E = None
    B_total = None
    B_occ = None
    try:
        g = state.get_graph()
        E = int(g.num_edges())
    except Exception:
        return E, B_total, B_occ

    try:
        b0 = level0_bstate(state.get_block_state())
        B_total = int(b0.get_B())
        blocks = b0.get_blocks()
        B_occ = int(len({int(blocks[v]) for v in g.vertices()}))
    except Exception:
        pass
    return E, B_total, B_occ


def greedy_minimize(state, tag="", niter=3, max_rounds=30, tol=1e-2, print_EB=False):
    """Greedy minimization via mcmc_sweep(beta=inf)."""
    deltas = []
    small = 0
    for r in range(max_rounds):
        dS, nmoves = state.mcmc_sweep(beta=np.inf, niter=niter)
        dS = float(dS)
        deltas.append(dS)

        if print_EB:
            E, B_total, B_occ = get_E_B(state)
            print(f"[{tag}] round={r:03d}  dS={dS:.6g}  nmoves={nmoves}  E={E}  B_total={B_total}  B_occ={B_occ}")
        else:
            print(f"[{tag}] round={r:03d}  dS={dS:.6g}  nmoves={nmoves}")

        if abs(dS) < tol:
            small += 1
        else:
            small = 0
        if small >= 5:
            break

    return np.array(deltas, dtype=float)


# ---------- theta robustness ----------
def infer_qt_from_theta(theta, g) -> int:
    """Infer theta dimension q_t from theta[v]."""
    v0 = g.vertex(0)
    t0 = theta[v0]
    try:
        float(t0)  # scalar?
        return 1
    except TypeError:
        try:
            return len(list(t0))
        except TypeError:
            arr = np.asarray(t0)
            return int(arr.size)


def export_state(state, out_prefix: str):
    """
    Robust save:
      - out_prefix.gt (topology)
      - out_prefix.npz (elist, w, theta, blocks)
    Never stores None (avoid pickling differences).
    """
    g = state.get_graph()
    w = state.get_x()
    theta = state.get_theta()

    g.save(out_prefix + ".gt")

    # edges + weights
    elist = []
    wlist = []
    for e in g.edges():
        elist.append((int(e.source()), int(e.target())))
        wlist.append(float(w[e]))
    elist = np.asarray(elist, dtype=np.int32)
    wlist = np.asarray(wlist, dtype=np.float64)

    # theta
    qt = infer_qt_from_theta(theta, g)
    if qt == 1:
        theta_arr = np.array([float(theta[v]) for v in g.vertices()], dtype=np.float64)
    else:
        theta_arr = np.zeros((int(g.num_vertices()), qt), dtype=np.float64)
        for i, v in enumerate(g.vertices()):
            tv = theta[v]
            try:
                theta_arr[i, :] = np.asarray(list(tv), dtype=np.float64)
            except TypeError:
                theta_arr[i, :] = np.asarray(tv, dtype=np.float64).reshape(-1)[:qt]

    # blocks
    blocks_present = 0
    blocks_arr = np.empty((0,), dtype=np.int32)
    try:
        b0 = level0_bstate(state.get_block_state())
        b = b0.get_blocks()
        blocks_arr = np.array([int(b[v]) for v in g.vertices()], dtype=np.int32)
        blocks_present = 1
    except Exception:
        pass

    np.savez_compressed(
        out_prefix + ".npz",
        elist=elist,
        w=wlist,
        theta=theta_arr,
        qt=np.array([int(qt)], dtype=np.int32),
        blocks_present=np.array([blocks_present], dtype=np.int8),
        blocks=blocks_arr,
        N=np.array([int(g.num_vertices())], dtype=np.int32),
        E=np.array([int(g.num_edges())], dtype=np.int32),
    )


# ---------- critical bug workaround: get_S() replacement ----------
def neg_model_ll_pseudolikelihood(state) -> float:
    """
    Safe replacement for state.get_S() in graph-tool 2.98 when has_zero=True.
    It matches get_S intention: entropy(sbm=False, tdist=False, xdist=False, density=False, xl1=0, tl1=0, alpha=1),
    but makes tdist/tl1 lists of length q_t (required when theta is vector).
    """
    g = state.get_graph()
    theta = state.get_theta()
    qt = infer_qt_from_theta(theta, g)

    tdist = [False] * qt
    tl1 = [0.0] * qt

    S = state.entropy(
        sbm=False,
        tdist=tdist,
        xdist=False,
        density=False,
        xl1=0.0,
        tl1=tl1,
        alpha=1,
        test=False
    )
    return float(S)


def build_eval_state_from_fitted(fitted_state, X_test):
    params = {}
    fitted_state.get_params(params)
    eval_state = gt.PseudoIsingBlockState(
        X_test, has_zero=True, directed=False, self_loops=False
    )
    eval_state.set_params(params)
    return eval_state


def heldout_loglik(fitted_state, X_test):
    eval_state = build_eval_state_from_fitted(fitted_state, X_test)
    return -neg_model_ll_pseudolikelihood(eval_state)


# ---------- CV helpers ----------
def kfold_indices(M, k=5, seed=1):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(M)
    return np.array_split(perm, k)


def save_folds_npz(path, folds, prefix="fold"):
    """Save variable-length folds safely as fold_0, fold_1, ..."""
    payload = {f"{prefix}_{i}": np.asarray(f, dtype=np.int32) for i, f in enumerate(folds)}
    payload["k"] = np.array([len(folds)], dtype=np.int32)
    payload["sizes"] = np.array([len(f) for f in folds], dtype=np.int32)
    np.savez_compressed(path, **payload)


# ---------- model fits ----------
def fit_mdl(X_train, with_sbm=True, print_EB=False, max_rounds=30, tol=1e-2):
    st = gt.PseudoIsingBlockState(
        X_train, has_zero=True, directed=False, self_loops=False
    )
    if not with_sbm:
        st.update_entropy_args(sbm=False)

    dS = greedy_minimize(
        st,
        tag=("MDL+SBM" if with_sbm else "MDL"),
        niter=MCMC_NITER,
        max_rounds=max_rounds,
        tol=tol,
        print_EB=print_EB,
    )
    return st, dS


def fit_l1(X_train, lam, l1_theta=False, max_rounds=30, tol=1e-2):
    st = gt.PseudoIsingBlockState(
        X_train,
        has_zero=True,
        directed=False,
        self_loops=False,
        disable_xdist=True,
        disable_tdist=bool(l1_theta),
    )

    if l1_theta:
        qt = infer_qt_from_theta(st.get_theta(), st.get_graph())
        st.update_entropy_args(xl1=float(lam), tl1=[float(lam)] * qt)
    else:
        st.update_entropy_args(xl1=float(lam))

    dS = greedy_minimize(
        st,
        tag=f"L1(lam={lam:.3g})",
        niter=MCMC_NITER,
        max_rounds=max_rounds,
        tol=tol,
        print_EB=False,
    )
    return st, dS


def cv_mdl(X, with_sbm=True, k=3, seed=1, max_rounds=20, tol=2e-2):
    N, M = X.shape
    folds = kfold_indices(M, k=k, seed=seed)
    scores = []
    for fi, test_idx in enumerate(folds):
        mask = np.ones(M, dtype=bool)
        mask[test_idx] = False
        X_train, X_test = X[:, mask], X[:, test_idx]
        print(f"[CV][MDL{' +SBM' if with_sbm else ''}] fold={fi} trainM={X_train.shape[1]} testM={X_test.shape[1]}")
        st, _ = fit_mdl(X_train, with_sbm=with_sbm, print_EB=False, max_rounds=max_rounds, tol=tol)
        ll = heldout_loglik(st, X_test)
        print(f"[CV][MDL{' +SBM' if with_sbm else ''}] fold={fi} heldout_loglik={ll:.6g}")
        scores.append(ll)
    return np.array(scores, dtype=float), folds


def cv_l1_select_lambda(X, lambdas, k=3, seed=1, l1_theta=False, max_rounds=20, tol=2e-2):
    N, M = X.shape
    folds = kfold_indices(M, k=k, seed=seed)

    all_ll = []
    mean_ll = []
    for lam in lambdas:
        print(f"[CV][L1] lambda={lam:.6g}")
        fold_ll = []
        for fi, test_idx in enumerate(folds):
            mask = np.ones(M, dtype=bool)
            mask[test_idx] = False
            X_train, X_test = X[:, mask], X[:, test_idx]
            st, _ = fit_l1(X_train, lam, l1_theta=l1_theta, max_rounds=max_rounds, tol=tol)
            ll = heldout_loglik(st, X_test)
            print(f"  fold={fi} heldout_loglik={ll:.6g}")
            fold_ll.append(ll)
        fold_ll = np.array(fold_ll, dtype=float)
        all_ll.append(fold_ll)
        mean_ll.append(float(fold_ll.mean()))
        print(f"[CV][L1] lambda={lam:.6g} mean_heldout_loglik={fold_ll.mean():.6g}")

    all_ll = np.array(all_ll, dtype=float)   # (L, k)
    mean_ll = np.array(mean_ll, dtype=float) # (L,)
    best_i = int(np.argmax(mean_ll))
    return best_i, mean_ll, all_ll, folds


# ---------- plotting (robust) ----------
def plot_weights(mdl_state, l1_state, out_path_png):
    try:
        g_mdl, w_mdl = mdl_state.get_graph(), mdl_state.get_x()
        g_l1,  w_l1  = l1_state.get_graph(),  l1_state.get_x()

        w_mdl_arr = np.array([float(w_mdl[e]) for e in g_mdl.edges()], dtype=float)
        w_l1_arr  = np.array([float(w_l1[e])  for e in g_l1.edges()],  dtype=float)

        plt.figure(figsize=(6.4, 4.2))

        if w_l1_arr.size > 0:
            lo = np.percentile(w_l1_arr, 1)
            hi = np.percentile(w_l1_arr, 99)
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                bins = np.linspace(lo, hi, 60)
                plt.hist(w_l1_arr, bins=bins, density=True, alpha=0.45, label="L1 (CV-selected)")
            else:
                plt.hist(w_l1_arr, bins=30, density=True, alpha=0.45, label="L1 (CV-selected)")
        else:
            plt.text(0.5, 0.5, "L1 has 0 edges\n(skip histogram)", ha="center", va="center", transform=plt.gca().transAxes)

        # MDL categories if available
        try:
            xvals = np.array(mdl_state.get_xvals(), dtype=float)
            xhist = np.array(mdl_state.get_xhist(), dtype=float)
            if xhist.sum() > 0:
                plt.stem(xvals, xhist / xhist.sum(), basefmt=" ", linefmt="k-", markerfmt="ko",
                         label="MDL(+SBM) categories")
            else:
                if w_mdl_arr.size > 0:
                    plt.plot(w_mdl_arr, np.zeros_like(w_mdl_arr), "k|", label="MDL(+SBM) weights")
        except Exception:
            if w_mdl_arr.size > 0:
                plt.plot(w_mdl_arr, np.zeros_like(w_mdl_arr), "k|", label="MDL(+SBM) weights")

        plt.xlabel("weight")
        plt.ylabel("density / mass")
        plt.title("Fig.3(c) weight distributions (trend preview)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path_png, dpi=220)
        plt.close()
    except Exception:
        print("[warn] plot_weights failed; will skip.")
        traceback.print_exc()


def plot_heldout(cv_mdl_nosbm, cv_mdl_sbm, cv_l1_best, out_path_png):
    try:
        plt.figure(figsize=(6.0, 3.8))
        xs = [0, 1, 2]
        plt.scatter(np.full_like(cv_mdl_nosbm, xs[0]), cv_mdl_nosbm, label="MDL (no SBM)")
        plt.scatter(np.full_like(cv_mdl_sbm,   xs[1]), cv_mdl_sbm,   label="MDL (+SBM)")
        plt.scatter(np.full_like(cv_l1_best,   xs[2]), cv_l1_best,   label="L1 (CV-selected)")
        plt.xticks(xs, ["MDL\n(no SBM)", "MDL\n(+SBM)", "L1\n(CV)"])
        plt.ylabel("held-out log-likelihood (pseudolikelihood)")
        plt.title("Fig.3(d) held-out likelihood (trend preview)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path_png, dpi=220)
        plt.close()
    except Exception:
        print("[warn] plot_heldout failed; will skip.")
        traceback.print_exc()


# ---------- main ----------
def main():
    ensure_dir(OUT_BASE_DIR)
    run_name = RUN_NAME or f"run_{now_string()}_seed{SEED}"
    out_dir = ensure_dir(os.path.join(OUT_BASE_DIR, run_name))
    log_path = os.path.join(out_dir, "run.log")

    tee = Tee(log_path)
    sys.stdout = tee

    t0 = time.time()
    summary = {
        "ok": True,
        "errors": [],
        "out_dir": out_dir,
    }

    try:
        seed_everything(SEED)

        cfg = dict(
            DATA_PATH=DATA_PATH,
            OUT_BASE_DIR=OUT_BASE_DIR,
            RUN_NAME=RUN_NAME,
            SEED=SEED,
            KFOLDS=KFOLDS,
            L1_LAMBDAS=L1_LAMBDAS,
            L1_THETA=L1_THETA,
            MCMC_NITER=MCMC_NITER,
            MAX_ROUNDS_FULL=MAX_ROUNDS_FULL,
            MAX_ROUNDS_CV=MAX_ROUNDS_CV,
            TOL_FULL=TOL_FULL,
            TOL_CV=TOL_CV,
            DRAW_NETWORKS=DRAW_NETWORKS,
            FAST_LAYOUT=FAST_LAYOUT,
        )
        cfg_hash = hash_config(cfg)
        cfg["CONFIG_HASH"] = cfg_hash

        meta = dict(
            time_start=str(datetime.now()),
            platform=platform.platform(),
            python=sys.version,
            numpy=np.__version__,
            graph_tool=getattr(gt, "__version__", "unknown"),
            config=cfg,
        )
        write_json(os.path.join(out_dir, "meta.json"), meta)

        print("[run] out_dir =", out_dir)
        print("[run] config hash =", cfg_hash)

        X = load_votes_npz(DATA_PATH)
        N, M = X.shape
        print(f"[data] X shape={X.shape}, unique={np.unique(X)}")

        write_json(os.path.join(out_dir, "data_info.json"), {
            "N": int(N), "M": int(M),
            "unique": np.unique(X),
            "mean": float(X.mean()),
            "frac_zero": float((X == 0).mean()),
        })

        # --- full MDL+SBM
        print("\n=== Fit: MDL + SBM (full data) ===")
        mdl_sbm_state, dS_mdl = fit_mdl(X, with_sbm=True, print_EB=True, max_rounds=MAX_ROUNDS_FULL, tol=TOL_FULL)
        np.save(os.path.join(out_dir, "mdl_sbm_dS.npy"), dS_mdl)
        export_state(mdl_sbm_state, os.path.join(out_dir, "mdl_sbm_full"))
        summary["E_mdl"] = int(mdl_sbm_state.get_graph().num_edges())
        summary["N"] = int(N)
        summary["M"] = int(M)
        print(f"[MDL+SBM] FINAL N={N} E={summary['E_mdl']}")

        # --- CV MDL+SBM and MDL(noSBM)
        print(f"\n=== {KFOLDS}-fold CV: MDL +SBM ===")
        cv_mdl_sbm, folds_mdl = cv_mdl(X, with_sbm=True, k=KFOLDS, seed=SEED, max_rounds=MAX_ROUNDS_CV, tol=TOL_CV)
        np.save(os.path.join(out_dir, "cv_mdl_sbm.npy"), cv_mdl_sbm)
        save_folds_npz(os.path.join(out_dir, "cv_folds_mdl_sbm.npz"), folds_mdl, prefix="fold")

        print(f"\n=== {KFOLDS}-fold CV: MDL (no SBM) ===")
        cv_mdl_nosbm, folds_mdl2 = cv_mdl(X, with_sbm=False, k=KFOLDS, seed=SEED, max_rounds=MAX_ROUNDS_CV, tol=TOL_CV)
        np.save(os.path.join(out_dir, "cv_mdl_nosbm.npy"), cv_mdl_nosbm)
        save_folds_npz(os.path.join(out_dir, "cv_folds_mdl_nosbm.npz"), folds_mdl2, prefix="fold")

        summary["cv_mdl_sbm_mean"] = float(cv_mdl_sbm.mean())
        summary["cv_mdl_nosbm_mean"] = float(cv_mdl_nosbm.mean())

        # --- L1 lambda selection
        print(f"\n=== {KFOLDS}-fold CV: L1 (lambda selection), |grid|={len(L1_LAMBDAS)} ===")
        best_i, mean_ll, all_ll, folds_l1 = cv_l1_select_lambda(
            X, L1_LAMBDAS, k=KFOLDS, seed=SEED, l1_theta=L1_THETA,
            max_rounds=MAX_ROUNDS_CV, tol=TOL_CV
        )
        best_lam = float(L1_LAMBDAS[best_i])
        np.save(os.path.join(out_dir, "l1_lambdas.npy"), L1_LAMBDAS)
        np.save(os.path.join(out_dir, "l1_mean_ll.npy"), mean_ll)
        np.save(os.path.join(out_dir, "l1_all_ll.npy"), all_ll)
        save_folds_npz(os.path.join(out_dir, "cv_folds_l1.npz"), folds_l1, prefix="fold")
        with open(os.path.join(out_dir, "best_lambda.txt"), "w", encoding="utf-8") as f:
            f.write(f"{best_lam:.10g}\n")

        summary["best_lambda"] = best_lam

        # --- fit L1 full data
        print("\n=== Fit: L1 (full data, selected lambda) ===")
        l1_state, dS_l1 = fit_l1(X, best_lam, l1_theta=L1_THETA, max_rounds=MAX_ROUNDS_FULL, tol=TOL_FULL)
        np.save(os.path.join(out_dir, "l1_full_dS.npy"), dS_l1)
        export_state(l1_state, os.path.join(out_dir, "l1_full"))
        summary["E_l1"] = int(l1_state.get_graph().num_edges())
        print(f"[L1] FINAL N={N} E={summary['E_l1']}")

        # --- plots (c)(d) (robust)
        plot_weights(mdl_sbm_state, l1_state, os.path.join(out_dir, "fig3c_weights.png"))
        l1_best_fold_ll = all_ll[best_i, :]
        plot_heldout(cv_mdl_nosbm, cv_mdl_sbm, l1_best_fold_ll, os.path.join(out_dir, "fig3d_heldout.png"))
        summary["cv_l1_best_mean"] = float(l1_best_fold_ll.mean())

    except Exception as e:
        summary["ok"] = False
        summary["errors"].append(str(e))
        print("\n[ERROR] exception occurred (script will still write summary.json):")
        traceback.print_exc()
    finally:
        summary["time_seconds"] = float(time.time() - t0)
        write_json(os.path.join(out_dir, "summary.json"), summary)

        sys.stdout = tee.stdout
        tee.close()

        # make sure user sees where to look
        print("[done] out_dir:", out_dir)
        print("Open summary.json to see E_mdl/E_l1 and held-out means.")


if __name__ == "__main__":
    main()