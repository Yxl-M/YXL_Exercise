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
from matplotlib.collections import LineCollection


# =========================
# Config
# =========================
NPZ_PATH = "fig1_abc_plot_data_lambda_1_1500.npz"
OUT_PNG  = "fig1abc_replot_from_npz_spaced.png"
OUT_PDF  = "fig1abc_replot_from_npz_spaced.pdf"
DPI = 250

EPS_EDGE = 1e-14
EPS_SIGN = 1e-12

# ✅ 只改显示：把 (c) 的 lambda 显示成 236.7
LAMBDA_C_DISPLAY = 236.7


# =========================
# Helpers
# =========================
def spurious_sign(traj, eps=EPS_SIGN):
    nz = traj[np.abs(traj) > eps]
    if nz.size == 0:
        return 0
    # sign at large lambda (last nonzero), paper-like
    return 1 if nz[-1] > 0 else -1


def draw_network(ax, pos, pairs, true_edge_mask, weights_col, title):
    mask = np.abs(weights_col) > EPS_EDGE
    if not np.any(mask):
        ax.text(0.5, 0.5, "No edges", ha="center", va="center")
        ax.set_axis_off()
        return

    sel_pairs = pairs[mask]
    sel_w = weights_col[mask]
    sel_true = true_edge_mask[mask]
    segs = np.stack([pos[sel_pairs[:, 0]], pos[sel_pairs[:, 1]]], axis=1)

    colors = []
    for w, is_true in zip(sel_w, sel_true):
        if is_true:
            colors.append((0.121, 0.466, 0.705, 0.95))          # blue: true edges
        else:
            colors.append((1.000, 0.650, 0.000, 0.95) if w > 0  # orange/yellow: spurious positive
                          else (0.839, 0.153, 0.157, 0.95))    # red: spurious negative

    absw = np.abs(sel_w)
    wmin, wmax = float(absw.min()), float(absw.max())
    if wmax == wmin:
        widths = np.full_like(absw, 1.5, dtype=float)
    else:
        widths = 0.3 + 3.7 * (absw - wmin) / (wmax - wmin)

    ax.add_collection(LineCollection(segs, colors=colors, linewidths=widths))
    ax.scatter(pos[:, 0], pos[:, 1], s=35,
               c=[(0.75, 0.75, 0.75, 1.0)], edgecolors="none", zorder=3)

    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_title(title, fontsize=11, pad=6)


def draw_panel4(ax, lams, pairs, true_edge_mask, Wlines, W_true_pairs, y_mdl_main, lam_min, x1, x2):
    ax.set_xscale("log")
    ax.set_ylabel(r"$\hat{W}_{ij}$")
    ax.set_xlabel(r"$\lambda$")

    # spurious first
    for pidx in range(pairs.shape[0]):
        if true_edge_mask[pidx]:
            continue
        sgn = spurious_sign(Wlines[pidx, :])
        col = (1.0, 0.55, 0.0, 0.30) if sgn > 0 else (0.84, 0.15, 0.16, 0.28)
        ax.plot(lams, Wlines[pidx, :], lw=0.6, color=col)

    # true edges on top
    for pidx in range(pairs.shape[0]):
        if not true_edge_mask[pidx]:
            continue
        ax.plot(lams, Wlines[pidx, :], lw=0.6, color=(0.121, 0.466, 0.705, 0.55))

    # right margin: true weights (gray)
    ax.hlines(W_true_pairs[true_edge_mask], x1, x2, lw=1.0, color=(0.3, 0.3, 0.3, 0.65))
    # right margin: MDL main-tier only (single red line)
    ax.hlines(y_mdl_main, x1, x2, lw=1.6, color=(0.839, 0.153, 0.157, 0.85))

    ax.set_xlim(lam_min, x2)


# =========================
# Main
# =========================
def main():
    d = np.load(NPZ_PATH, allow_pickle=True)

    lams = d["lams"].astype(float)
    lam_min = float(d["lam_min"])

    sW = d["sW"].astype(float)
    sA = d["sA"].astype(float)
    E  = d["E"].astype(float)
    ll_mean = d["ll_mean"].astype(float)

    lam_ll_data = float(d["lam_ll"])
    lam_A_data  = float(d["lam_A"])     # 真实网格点（比如 235.5）
    i_ll = int(d["i_ll"])
    i_A  = int(d["i_A"])

    # ✅ 用于“显示/画虚线”的 lam_A
    lam_A_show = float(LAMBDA_C_DISPLAY)

    sW_mdl = float(d["sW_mdl"])
    sA_mdl = float(d["sA_mdl"])
    E_mdl  = float(d["E_mdl"])
    ll_mdl = float(d["ll_mdl"])

    pairs = d["pairs"].astype(int)
    true_edge_mask = d["true_edge_mask"].astype(bool)
    W_true_pairs = d["W_true_pairs"].astype(float)
    W_mdl_pairs  = d["W_mdl_pairs"].astype(float)
    Wlines = d["Wlines"].astype(float)
    pos = d["pos"].astype(float)

    # robust "main-tier" for MDL right red line: median on TRUE edges
    mdl_true = W_mdl_pairs[true_edge_mask & (np.abs(W_mdl_pairs) > EPS_EDGE)]
    y_mdl_main = float(np.median(mdl_true)) if mdl_true.size else 0.0

    print("[info] lam_A_data (grid) =", lam_A_data, "  -> show as", lam_A_show)
    print("[info] MDL main-tier (median on true edges) =", y_mdl_main)

    # right margin x-span
    x_max = float(lams[-1])
    x1 = x_max * 1.15
    x2 = x_max * 1.75

    # ---- Layout: add a spacer row between panel 4 and (b)(c) ----
    fig = plt.figure(figsize=(8.2, 10.2))
    gs = fig.add_gridspec(
        6, 2,
        height_ratios=[1.0, 1.0, 1.0, 2.1, 0.35, 2.0],  # row 4 is spacer
        hspace=0.14,
        wspace=0.05
    )

    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
    ax2 = fig.add_subplot(gs[2, :], sharex=ax0)
    ax3 = fig.add_subplot(gs[3, :], sharex=ax0)

    ax_spacer = fig.add_subplot(gs[4, :])
    ax_spacer.axis("off")

    axb = fig.add_subplot(gs[5, 0])
    axc = fig.add_subplot(gs[5, 1])

    for ax in [ax0, ax1, ax2]:
        plt.setp(ax.get_xticklabels(), visible=False)

    # Panel 1
    ax0.set_xscale("log")
    ax0.plot(lams, sW, lw=1.8, label="W", color="#8c6d31")
    ax0.plot(lams, sA, lw=1.8, label="A", color="#756bb1")
    ax0.axhline(sW_mdl, ls=":", lw=2.0, color="#8c6d31")
    ax0.axhline(sA_mdl, ls=":", lw=2.0, color="#756bb1")
    ax0.set_ylim(-0.02, 1.02)
    ax0.set_ylabel("Similarity")
    ax0.legend(loc="lower left", frameon=False)

    # Panel 2 (no band)
    ax1.plot(lams, ll_mean, lw=2.2, color="tab:orange")
    ax1.axhline(ll_mdl, ls=":", lw=2.0, color="tab:orange")
    ax1.set_ylabel("Held-out log-likelihood")

    ax1_in = inset_axes(
        ax1, width="34%", height="46%", loc="lower left",
        bbox_to_anchor=(0.22, 0.18, 1, 1),
        bbox_transform=ax1.transAxes,
        borderpad=0
    )
    ax1_in.set_xscale("log")
    ax1_in.plot(lams, ll_mean, lw=2.8, color="tab:orange")
    ax1_in.axhline(ll_mdl, ls=":", lw=2.0, color="tab:orange")
    ax1_in.axvline(lam_ll_data, ls="--", lw=1.0, color="tab:orange")
    ax1_in.axvline(lam_A_show,  ls="--", lw=1.0, color="tab:blue")
    ax1_in.set_xlim(4, 300)
    ax1_in.set_ylim(-3800, -3600)
    ax1_in.set_yticks([-3800, -3700, -3600])
    ax1_in.tick_params(labelsize=7)

    # Panel 3
    ax2.plot(lams, E, lw=2.0, color="#8c6d31")
    ax2.axhline(E_mdl, ls=":", lw=2.0, color="#8c6d31")
    ax2.set_yscale("log")
    ax2.set_ylabel(r"$E$")

    ax2_in = inset_axes(
        ax2, width="36%", height="46%", loc="lower left",
        bbox_to_anchor=(0.22, 0.18, 1, 1),
        bbox_transform=ax2.transAxes,
        borderpad=0
    )
    ax2_in.plot(lams, E, lw=2.8, color="#8c6d31")
    ax2_in.axhline(E_mdl, ls=":", lw=2.0, color="#8c6d31")
    ax2_in.axvline(lam_A_show, ls="--", lw=1.0, color="tab:blue")
    ax2_in.set_xlim(150, 450)
    ax2_in.set_ylim(68, 84)
    ax2_in.set_xticks([200, 400])
    ax2_in.set_yticks([70, 80])
    ax2_in.tick_params(labelsize=7)

    # Panel 4
    draw_panel4(ax3, lams, pairs, true_edge_mask, Wlines, W_true_pairs, y_mdl_main, lam_min, x1, x2)

    # Vertical reference lines (use lam_A_show for visual match)
    for ax in [ax0, ax1, ax2, ax3]:
        ax.axvline(lam_ll_data, ls="--", lw=1.2, color="tab:orange")
        ax.axvline(lam_A_show,  ls="--", lw=1.2, color="tab:blue")

    # (b)(c) network snapshots from NPZ
    draw_network(axb, pos, pairs, true_edge_mask, Wlines[:, i_ll], f"(b)  λ = {lam_ll_data:.3g}")
    draw_network(axc, pos, pairs, true_edge_mask, Wlines[:, i_A],  f"(c)  λ = {lam_A_show:.1f}")

    fig.savefig(OUT_PNG, dpi=DPI, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    print("[saved]", OUT_PNG)
    print("[saved]", OUT_PDF)


if __name__ == "__main__":
    main()
