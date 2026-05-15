#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import graph_tool.all as gt

# -------------------------
# Fig.1 parameters (paper)
# -------------------------
M = 1000
folds = 5
mu = 0.22
sigma = 0.01

seed_weights = 1
seed_dyn = 2
seed_infer = 3

# ✅ lambda range: 1–1500
lam_min, lam_max, lam_n = 1.0, 1500.0, 80
lams = np.logspace(np.log10(lam_min), np.log10(lam_max), lam_n)

OUT_FIG = "fig1_abc_lambda_1_1500.png"
OUT_NPZ = "fig1_abc_plot_data_lambda_1_1500.npz"
DPI = 250

# -------------------------
# Utilities
# -------------------------
def seed_all(seed: int):
    np.random.seed(seed)
    gt.seed_rng(seed)

def as_float(x):
    """Convert graph-tool scalar/vector<double> -> float (take 1st component if vector)."""
    try:
        return float(x)
    except TypeError:
        try:
            return float(x[0])
        except Exception:
            return float(list(x)[0])

def build_true_graph():
    g = gt.collection.data["karate"].copy()
    g.set_directed(False)

    seed_all(seed_weights)
    w = g.new_ep("double")
    w.a = np.random.normal(mu, sigma, g.num_edges())
    return g, w

def simulate_ising(g, w):
    seed_all(seed_dyn)
    istate = gt.IsingGlauberState(g, w=w)

    X = [istate.get_state().a.copy()]
    for _ in range(M):
        istate.iterate_sync()
        X.append(istate.get_state().a.copy())

    X = np.array(X, dtype=np.int8).T  # shape (N, M+1)
    return X

def split_segments(X, K):
    """Split along time into K contiguous segments for CV."""
    T = X.shape[1]
    cuts = np.linspace(0, T, K + 1, dtype=int)
    return [X[:, cuts[k]:cuts[k+1]] for k in range(K)]

def optimize_min_dl(state, max_outer=60, niter=10, tol=1e-3):
    """Greedy minimization with beta=inf."""
    last = None
    for _ in range(max_outer):
        ret = state.mcmc_sweep(beta=np.inf, niter=niter)
        dS = ret[0] if isinstance(ret, tuple) else ret
        if last is not None and abs(dS) < tol:
            break
        last = dS
    return state

def infer_l1_full(X, lam):
    seed_all(seed_infer)
    st = gt.IsingGlauberBlockState(
        X,
        directed=False,
        self_loops=False,
        disable_xdist=True,
        disable_tdist=True,
    )
    st.update_entropy_args(xl1=float(lam))
    optimize_min_dl(st)
    return st.get_graph(), st.get_x(), st.get_theta()

def infer_mdl_full(X, sbm_off=True):
    seed_all(seed_infer)
    st = gt.IsingGlauberBlockState(
        X,
        directed=False,
        self_loops=False,
        disable_xdist=True,
        disable_tdist=True,
    )
    if sbm_off:
        st.update_entropy_args(sbm=False)
    optimize_min_dl(st)
    return st.get_graph(), st.get_x(), st.get_theta()

def graph_to_dense_W(u, w_r):
    n = u.num_vertices()
    W = np.zeros((n, n), dtype=float)
    for e in u.edges():
        i = int(e.source()); j = int(e.target())
        wij = as_float(w_r[e])
        W[i, j] = wij
        W[j, i] = wij
    return W

def theta_to_vec(u, theta_r):
    n = u.num_vertices()
    th = np.zeros(n, dtype=float)
    for v in u.vertices():
        th[int(v)] = as_float(theta_r[v])
    return th

def loglik_segment(W, theta, Xseg):
    """Kinetic Ising log-likelihood on a segment."""
    if Xseg.shape[1] < 2:
        return np.nan
    S_prev = Xseg[:, :-1].astype(float)
    S_next = Xseg[:, 1:].astype(float)
    H = W @ S_prev + theta[:, None]
    return float(np.sum(S_next * H - np.log(2.0 * np.cosh(H))))

def make_pos(g):
    # deterministic if RNG seeded + 1 thread; still we will SAVE pos to NPZ
    return gt.sfdp_layout(g)

def draw_inferred_network(u, w_r, g_true, pos, out_png, size=(650, 500)):
    true_edges = set()
    for e in g_true.edges():
        i, j = int(e.source()), int(e.target())
        if i > j: i, j = j, i
        true_edges.add((i, j))

    ecolor = u.new_ep("vector<double>")
    ewidth = u.new_ep("double")

    absw = np.array([abs(as_float(w_r[e])) for e in u.edges()], dtype=float)
    if absw.size == 0:
        absw = np.array([1.0])
    wmin, wmax = float(absw.min()), float(absw.max())
    if wmax == wmin:
        wmax = wmin + 1e-12

    def scale_width(x):
        return 0.3 + 3.7 * (x - wmin) / (wmax - wmin)

    for e in u.edges():
        i, j = int(e.source()), int(e.target())
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in true_edges:
            ecolor[e] = [0.121, 0.466, 0.705, 0.95]  # blue
        else:
            ecolor[e] = [0.839, 0.153, 0.157, 0.95]  # red
        ewidth[e] = scale_width(abs(as_float(w_r[e])))

    vfill = u.new_vp("vector<double>")
    for v in u.vertices():
        vfill[v] = [0.75, 0.75, 0.75, 1.0]

    gt.graph_draw(
        u,
        pos=pos,
        output=out_png,
        output_size=size,
        vertex_fill_color=vfill,
        vertex_size=10,
        edge_color=ecolor,
        edge_pen_width=ewidth,
        bg_color=[1, 1, 1, 1],
    )

def build_pair_index(N: int):
    pairs = []
    pair2idx = {}
    idx = 0
    for i in range(N):
        for j in range(i + 1, N):
            pairs.append((i, j))
            pair2idx[(i, j)] = idx
            idx += 1
    return np.array(pairs, dtype=int), pair2idx

def mode_main_tier(values, ndigits=6):
    """Return the mode of values after rounding (for 'main tier' red line)."""
    if values.size == 0:
        return 0.0
    r = np.round(values.astype(float), ndigits)
    uniq, counts = np.unique(r, return_counts=True)
    return float(uniq[np.argmax(counts)])

def classify_spurious_sign(line: np.ndarray, eps: float = 1e-12) -> int:
    """
    Classify a whole trajectory as +/-. Heuristic:
    take the first |value|>eps along the path.
    """
    for v in line:
        if abs(v) > eps:
            return 1 if v > 0 else -1
    return 0

# -------------------------
# Plot from arrays (NO recompute)
# -------------------------
def plot_fig1abc_from_data(data: dict, out_png: str):
    lams = data["lams"]
    sW, sA = data["sW"], data["sA"]
    E = data["E"]
    ll_mean = data["ll_mean"]
    lam_ll, lam_A = float(data["lam_ll"]), float(data["lam_A"])
    sW_mdl, sA_mdl = float(data["sW_mdl"]), float(data["sA_mdl"])
    E_mdl, ll_mdl = float(data["E_mdl"]), float(data["ll_mdl"])

    pairs = data["pairs"]
    true_edge_mask = data["true_edge_mask"].astype(bool)
    Wlines = data["Wlines"]
    W_true_pairs = data["W_true_pairs"]
    y_mdl_main = float(data["y_mdl_main"])

    # Right-margin bars x-range
    lam_max = float(data["lam_max"])
    x_max = lams[-1]
    x1 = x_max * 1.15
    x2 = x_max * 1.75

    # -------- plot Fig.1-style layout --------
    fig = plt.figure(figsize=(8.2, 9.8))
    gs = fig.add_gridspec(
        5, 2,
        height_ratios=[1.0, 1.0, 1.0, 2.1, 2.0],
        hspace=0.12,
        wspace=0.05
    )

    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
    ax2 = fig.add_subplot(gs[2, :], sharex=ax0)
    ax3 = fig.add_subplot(gs[3, :], sharex=ax0)
    axb = fig.add_subplot(gs[4, 0])
    axc = fig.add_subplot(gs[4, 1])

    for ax in [ax0, ax1, ax2]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # (a1) similarity
    ax0.set_xscale("log")
    ax0.plot(lams, sW, lw=1.8, label="W", color="#8c6d31")
    ax0.plot(lams, sA, lw=1.8, label="A", color="#756bb1")
    ax0.axhline(sW_mdl, ls=":", lw=2.0, color="#8c6d31")
    ax0.axhline(sA_mdl, ls=":", lw=2.0, color="#756bb1")
    ax0.set_ylim(-0.02, 1.02)
    ax0.set_ylabel("Similarity")
    ax0.legend(loc="lower left", frameon=False)

    # (a2) held-out log-likelihood (✅ no band)
    ax1.plot(lams, ll_mean, lw=2.2, color="tab:orange")
    ax1.axhline(ll_mdl, ls=":", lw=2.0, color="tab:orange")
    ax1.set_ylabel("Held-out log-likelihood")

    # inset for (a2): smaller + right-shift, y in [-3800, -3600]
    ax1_in = inset_axes(
        ax1, width="34%", height="46%",
        loc="lower left",
        bbox_to_anchor=(0.22, 0.18, 1, 1),
        bbox_transform=ax1.transAxes,
        borderpad=0
    )
    ax1_in.set_xscale("log")
    ax1_in.plot(lams, ll_mean, lw=2.8, color="tab:orange")
    ax1_in.axhline(ll_mdl, ls=":", lw=2.0, color="tab:orange")
    ax1_in.axvline(lam_ll, ls="--", lw=1.0, color="tab:orange")
    ax1_in.axvline(lam_A,  ls="--", lw=1.0, color="tab:blue")
    ax1_in.set_xlim(4, 300)
    ax1_in.set_ylim(-3800, -3600)
    ax1_in.set_yticks([-3800, -3700, -3600])
    ax1_in.tick_params(labelsize=7)

    # (a3) E
    ax2.plot(lams, E, lw=2.0, color="#8c6d31")
    ax2.axhline(E_mdl, ls=":", lw=2.0, color="#8c6d31")
    ax2.set_yscale("log")
    ax2.set_ylabel(r"$E$")

    # inset for (a3): smaller + right-shift, linear-x window ~[150,450]
    ax2_in = inset_axes(
        ax2, width="36%", height="46%",
        loc="lower left",
        bbox_to_anchor=(0.22, 0.18, 1, 1),
        bbox_transform=ax2.transAxes,
        borderpad=0
    )
    ax2_in.plot(lams, E, lw=2.8, color="#8c6d31")
    ax2_in.axhline(E_mdl, ls=":", lw=2.0, color="#8c6d31")
    ax2_in.axvline(lam_A, ls="--", lw=1.0, color="tab:blue")
    ax2_in.set_xlim(150, 450)
    ax2_in.set_ylim(68, 84)
    ax2_in.set_xticks([200, 400])
    ax2_in.set_yticks([70, 80])
    ax2_in.tick_params(labelsize=7)

    # (a4) weights trajectories with sign-split spurious + right margin bars
    ax3.set_xscale("log")
    ax3.set_ylabel(r"$\hat{W}_{ij}$")
    ax3.set_xlabel(r"$\lambda$")

    # plot spurious first
    for pidx, (i, j) in enumerate(pairs):
        if true_edge_mask[pidx]:
            continue
        sgn = classify_spurious_sign(Wlines[pidx, :])
        if sgn > 0:
            col = (1.0, 0.55, 0.0, 0.30)  # orange-ish
        else:
            col = (0.84, 0.15, 0.16, 0.28)  # red
        ax3.plot(lams, Wlines[pidx, :], lw=0.6, color=col)

    # true edges on top
    for pidx, (i, j) in enumerate(pairs):
        if not true_edge_mask[pidx]:
            continue
        col = (0.121, 0.466, 0.705, 0.55)  # blue
        ax3.plot(lams, Wlines[pidx, :], lw=0.6, color=col)

    # right-side bars: true weights (grey)
    ax3.hlines(W_true_pairs[true_edge_mask], x1, x2, lw=1.0, color=(0.3, 0.3, 0.3, 0.65))

    # right-side: MDL main-tier only (single red line)
    ax3.hlines(y_mdl_main, x1, x2, lw=1.6, color=(0.839, 0.153, 0.157, 0.85))

    ax3.set_xlim(lam_min, x2)

    # vertical reference lines (color-coded)
    for ax in [ax0, ax1, ax2, ax3]:
        ax.axvline(lam_ll, ls="--", lw=1.2, color="tab:orange")
        ax.axvline(lam_A,  ls="--", lw=1.2, color="tab:blue")

    # (b)(c) load images already rendered by main()
    img_b = plt.imread(data["tmp_b"])
    img_c = plt.imread(data["tmp_c"])
    axb.imshow(img_b); axb.set_axis_off(); axb.set_title(f"(b)  λ = {lam_ll:.3g}", fontsize=11)
    axc.imshow(img_c); axc.set_axis_off(); axc.set_title(f"(c)  λ = {lam_A:.3g}", fontsize=11)

    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

# -------------------------
# Main
# -------------------------
def main():
    try:
        gt.openmp_set_num_threads(1)
    except Exception:
        pass

    g_true, w_true = build_true_graph()
    X = simulate_ising(g_true, w_true)
    N = g_true.num_vertices()
    print(f"[info] N={N}, true E={g_true.num_edges()}, X.shape={X.shape}")

    segments = split_segments(X, folds)

    sW = np.zeros(lam_n)
    sA = np.zeros(lam_n)
    E = np.zeros(lam_n, dtype=int)
    ll_mean = np.zeros(lam_n)
    ll_std = np.zeros(lam_n)

    inferred_cache = {}

    # pair bookkeeping
    pairs, pair2idx = build_pair_index(N)
    npairs = pairs.shape[0]

    # true edge mask + true weights per pair
    true_edge_mask = np.zeros(npairs, dtype=bool)
    W_true_pairs = np.zeros(npairs, dtype=float)
    for e in g_true.edges():
        i, j = int(e.source()), int(e.target())
        a, b = (i, j) if i < j else (j, i)
        pidx = pair2idx[(a, b)]
        true_edge_mask[pidx] = True
        W_true_pairs[pidx] = as_float(w_true[e])

    # scan lambdas
    for t, lam in enumerate(lams):
        # full fit for similarity + cache
        u, w_r, th_r = infer_l1_full(X, lam)
        inferred_cache[t] = (u, w_r, th_r)

        sW[t] = gt.similarity(g_true, u, w_true, w_r)
        sA[t] = gt.similarity(g_true, u)
        E[t] = u.num_edges()

        # CV held-out ll
        lls = []
        for k in range(folds):
            X_test = segments[k]
            X_train = np.concatenate([segments[i] for i in range(folds) if i != k], axis=1)

            u_k, w_k, th_k = infer_l1_full(X_train, lam)
            Wk = graph_to_dense_W(u_k, w_k)
            thetak = theta_to_vec(u_k, th_k)
            lls.append(loglik_segment(Wk, thetak, X_test))

        lls = np.array(lls, dtype=float)
        ll_mean[t] = float(np.nanmean(lls))
        ll_std[t] = float(np.nanstd(lls, ddof=1))

        if (t + 1) % 10 == 0:
            print(f"[scan] {t+1}/{lam_n}  lam={lam:.3g}  "
                  f"E={E[t]}  sW={sW[t]:.3f}  sA={sA[t]:.3f}  ll={ll_mean[t]:.1f}")

    # choose points
    i_ll = int(np.argmax(ll_mean))
    i_A = int(np.argmax(sA))
    lam_ll = float(lams[i_ll])
    lam_A = float(lams[i_A])

    print("\n=== Selected lambdas ===")
    print(f"max held-out ll: lam={lam_ll:.4g}, E={E[i_ll]}, sW={sW[i_ll]:.3f}, sA={sA[i_ll]:.3f}, ll={ll_mean[i_ll]:.1f}")
    print(f"max binarized sA: lam={lam_A:.4g},  E={E[i_A]},  sW={sW[i_A]:.3f},  sA={sA[i_A]:.3f},  ll={ll_mean[i_A]:.1f}")

    # MDL dashed baselines + per-pair MDL weights
    u_mdl, w_mdl, th_mdl = infer_mdl_full(X, sbm_off=True)
    sW_mdl = float(gt.similarity(g_true, u_mdl, w_true, w_mdl))
    sA_mdl = float(gt.similarity(g_true, u_mdl))
    E_mdl = int(u_mdl.num_edges())

    lls_mdl = []
    for k in range(folds):
        X_test = segments[k]
        X_train = np.concatenate([segments[i] for i in range(folds) if i != k], axis=1)
        u_k, w_k, th_k = infer_mdl_full(X_train, sbm_off=True)
        Wk = graph_to_dense_W(u_k, w_k)
        thetak = theta_to_vec(u_k, th_k)
        lls_mdl.append(loglik_segment(Wk, thetak, X_test))
    ll_mdl = float(np.nanmean(np.array(lls_mdl, dtype=float)))

    # MDL weights per pair
    W_mdl_pairs = np.zeros(npairs, dtype=float)
    for e in u_mdl.edges():
        i, j = int(e.source()), int(e.target())
        a, b = (i, j) if i < j else (j, i)
        W_mdl_pairs[pair2idx[(a, b)]] = as_float(w_mdl[e])

    # MDL main-tier (mode) for the single red line at right margin
    y_mdl_main = mode_main_tier(W_mdl_pairs[np.abs(W_mdl_pairs) > 1e-14], ndigits=6)

    # weights trajectories for all pairs across lambdas
    Wlines = np.zeros((npairs, lam_n), dtype=float)
    for t in range(lam_n):
        u, w_r, _ = inferred_cache[t]
        for e in u.edges():
            i, j = int(e.source()), int(e.target())
            a, b = (i, j) if i < j else (j, i)
            Wlines[pair2idx[(a, b)], t] = as_float(w_r[e])

    # network panels (b)(c)
    pos = make_pos(g_true)
    # also SAVE pos as numpy for future reproduction
    pos_arr = np.zeros((N, 2), dtype=float)
    for v in g_true.vertices():
        xy = pos[v]
        pos_arr[int(v), 0] = float(xy[0])
        pos_arr[int(v), 1] = float(xy[1])

    tmp_b = "_net_b.png"
    tmp_c = "_net_c.png"
    u_ll, w_ll, _ = inferred_cache[i_ll]
    u_A,  w_A,  _ = inferred_cache[i_A]
    draw_inferred_network(u_ll, w_ll, g_true, pos, tmp_b)
    draw_inferred_network(u_A,  w_A,  g_true, pos, tmp_c)

    # save ALL plot data for Fig.1(a)(b)(c)
    np.savez(
        OUT_NPZ,
        # lambda grid
        lams=lams, lam_min=lam_min, lam_max=lam_max, lam_n=lam_n,
        # curves
        sW=sW, sA=sA, E=E,
        ll_mean=ll_mean, ll_std=ll_std,
        # selected lambdas
        i_ll=i_ll, i_A=i_A, lam_ll=lam_ll, lam_A=lam_A,
        # MDL baselines
        sW_mdl=sW_mdl, sA_mdl=sA_mdl, E_mdl=E_mdl, ll_mdl=ll_mdl,
        # pairwise data for panel4 / and for reconstructing (b)(c) graphs later
        pairs=pairs,
        true_edge_mask=true_edge_mask,
        W_true_pairs=W_true_pairs,
        W_mdl_pairs=W_mdl_pairs,
        y_mdl_main=y_mdl_main,
        Wlines=Wlines,
        # layout (so future drawing doesn't depend on sfdp randomness)
        pos=pos_arr,
        # simulation params for record
        M=M, folds=folds, mu=mu, sigma=sigma,
        seed_weights=seed_weights, seed_dyn=seed_dyn, seed_infer=seed_infer,
    )

    # plot final fig using in-memory arrays (no recompute)
    data = dict(
        lams=lams, sW=sW, sA=sA, E=E, ll_mean=ll_mean,
        lam_ll=lam_ll, lam_A=lam_A,
        sW_mdl=sW_mdl, sA_mdl=sA_mdl, E_mdl=E_mdl, ll_mdl=ll_mdl,
        pairs=pairs, true_edge_mask=true_edge_mask, Wlines=Wlines,
        W_true_pairs=W_true_pairs, y_mdl_main=y_mdl_main,
        lam_max=lam_max,
        tmp_b=tmp_b, tmp_c=tmp_c
    )
    plot_fig1abc_from_data(data, OUT_FIG)

    print(f"\n[saved] {OUT_FIG}")
    print(f"[saved] {OUT_NPZ}")

if __name__ == "__main__":
    main()
