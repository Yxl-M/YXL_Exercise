#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
从三份结果中统一绘制 Fig.3 风格图。

读取：
- out_fig3_split/l1/*
- out_fig3_split/mdl/*
- out_fig3_split/mdl_sbm/*

输出：
- fig3a_mdl_sbm_network.png/pdf
- fig3b_l1_network.png/pdf
- fig3c_weight_distributions.png/pdf
- fig3d_cv_comparison.png/pdf
- fig3_reproduction_combined.png/pdf

风格目标（尽量接近论文）：
- (a) MDL + SBM：灰色边 + 节点按 block 着色，边粗细对应权重。
- (b) L1 + CV：负边红色，正边浅灰，节点颜色来自对 L1 网络拟合的 SBM。
- (c) L1 用灰色直方图，MDL+SBM 用绿色离散 spike。
- (d) 三个方法的 5-fold mean held-out log-likelihood，带误差条。
"""

import os
os.environ["MPLBACKEND"] = "Agg"

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib import gridspec

OUTROOT = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.3复现图3/3.3图3/out_fig3_split"
L1_DIR = Path(OUTROOT) / "l1"
MDL_DIR = Path(OUTROOT) / "mdl"
MDL_SBM_DIR = Path(OUTROOT) / "mdl_sbm"
PLOT_DIR = Path(OUTROOT) / "plots"

FIG_DPI = 220
NETWORK_NODE_SIZE_A = 4.5
NETWORK_NODE_SIZE_B = 4.0
NEG_COLOR = (0.78, 0.12, 0.10, 0.18)
POS_COLOR = (0.72, 0.72, 0.72, 0.10)
MDL_EDGE_COLOR = (0.72, 0.72, 0.72, 0.28)
SPIKE_COLOR = "forestgreen"
HIST_COLOR = "#bfbfbf"


def make_outdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def block_palette(blocks):
    blocks = np.asarray(blocks, dtype=int)
    uniq = np.unique(blocks)
    cmap = plt.get_cmap("tab20")
    color_map = {b: cmap(i % 20) for i, b in enumerate(uniq)}
    colors = np.array([color_map[b] for b in blocks])
    return colors


def rescale_positions(pos):
    pos = np.asarray(pos, dtype=float).copy()
    if pos.ndim != 2 or pos.shape[1] != 2:
        raise ValueError("positions must be (N,2)")
    xmin, ymin = pos.min(axis=0)
    xmax, ymax = pos.max(axis=0)
    dx = xmax - xmin if xmax > xmin else 1.0
    dy = ymax - ymin if ymax > ymin else 1.0
    pos[:, 0] = (pos[:, 0] - xmin) / dx
    pos[:, 1] = (pos[:, 1] - ymin) / dy
    return pos


def line_segments_from_edges(pos, df_edges):
    p = np.asarray(pos, dtype=float)
    segs = np.stack([p[df_edges["u"].to_numpy(int)], p[df_edges["v"].to_numpy(int)]], axis=1)
    return segs


def draw_network_mdl(ax, pos, df_edges, node_blocks):
    pos = rescale_positions(pos)
    segs = line_segments_from_edges(pos, df_edges)
    w = np.abs(df_edges["weight"].to_numpy(dtype=float))
    if len(w) == 0:
        w_scaled = np.array([])
    else:
        q1, q9 = np.quantile(w, [0.05, 0.95]) if len(w) >= 5 else (w.min(), w.max())
        denom = (q9 - q1) if q9 > q1 else 1.0
        w_scaled = 0.15 + 1.7 * np.clip((w - q1) / denom, 0, 1)

    lc = LineCollection(segs, colors=[MDL_EDGE_COLOR], linewidths=w_scaled, zorder=1)
    ax.add_collection(lc)

    node_colors = block_palette(node_blocks)
    ax.scatter(pos[:, 0], pos[:, 1], s=NETWORK_NODE_SIZE_A, c=node_colors, linewidths=0, zorder=3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_axis_off()


def draw_network_l1(ax, pos, df_edges, node_blocks):
    pos = rescale_positions(pos)
    segs = line_segments_from_edges(pos, df_edges)
    w = df_edges["weight"].to_numpy(dtype=float)
    absw = np.abs(w)
    if len(absw) == 0:
        width = np.array([])
    else:
        q1, q9 = np.quantile(absw, [0.05, 0.95]) if len(absw) >= 5 else (absw.min(), absw.max())
        denom = (q9 - q1) if q9 > q1 else 1.0
        width = 0.08 + 1.4 * np.clip((absw - q1) / denom, 0, 1)

    neg_mask = w < 0
    pos_mask = ~neg_mask
    if np.any(pos_mask):
        lc_pos = LineCollection(segs[pos_mask], colors=[POS_COLOR], linewidths=width[pos_mask], zorder=1)
        ax.add_collection(lc_pos)
    if np.any(neg_mask):
        lc_neg = LineCollection(segs[neg_mask], colors=[NEG_COLOR], linewidths=width[neg_mask], zorder=2)
        ax.add_collection(lc_neg)

    node_colors = block_palette(node_blocks)
    ax.scatter(pos[:, 0], pos[:, 1], s=NETWORK_NODE_SIZE_B, c=node_colors, linewidths=0, zorder=3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_axis_off()


def draw_panel_c(ax, l1_weights, mdl_cats):
    l1_weights = np.asarray(l1_weights, dtype=float)
    if len(l1_weights) > 0:
        ax.hist(l1_weights, bins=60, density=True, color=HIST_COLOR, alpha=0.95,
                edgecolor="white", linewidth=0.3, label=r"$L_1$ cross-validation")

    if len(mdl_cats) > 0:
        x = mdl_cats["weight"].to_numpy(dtype=float)
        y = mdl_cats["count"].to_numpy(dtype=float)
        y = y / y.sum() if y.sum() > 0 else y
        ax.vlines(x, ymin=1e-4, ymax=y, color=SPIKE_COLOR, linewidth=1.4, zorder=3)
        ax.scatter(x, y, s=12, color=SPIKE_COLOR, zorder=4, label="MDL + SBM")

    ax.set_yscale("log")
    ax.set_xlabel(r"$W_{ij}$")
    ax.set_ylabel("Probability density")
    ax.legend(frameon=True, fontsize=7, loc="upper right", handlelength=1.3)
    ax.tick_params(axis="both", labelsize=8)


def draw_panel_d(ax, l1_summary, mdl_summary, mdl_sbm_summary):
    labels = [r"$L_1$", "MDL", "MDL + SBM"]
    means = [
        l1_summary["cv_mean_best"],
        mdl_summary["cv_mean"],
        mdl_sbm_summary["cv_mean"],
    ]
    stds = [
        l1_summary["cv_std_best"],
        mdl_summary["cv_std"],
        mdl_sbm_summary["cv_std"],
    ]

    x = np.arange(3)
    ax.errorbar(x, means, yerr=stds, fmt="s", ms=4.5, elinewidth=1.0, capsize=2.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Held-out log-likelihood")
    ax.tick_params(axis="both", labelsize=8)


def save_single_panel(fig, ax, out_png: Path, out_pdf: Path):
    fig.tight_layout()
    fig.savefig(out_png, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    make_outdir(PLOT_DIR)

    l1_edges = pd.read_csv(L1_DIR / "l1_full_edges.csv")
    l1_nodes = pd.read_csv(L1_DIR / "l1_node_blocks.csv")
    l1_pos = np.load(L1_DIR / "l1_positions.npy")
    l1_weights = np.load(L1_DIR / "l1_weights.npy")
    l1_summary = load_json(L1_DIR / "l1_summary.json")

    mdl_summary = load_json(MDL_DIR / "mdl_summary.json")

    mdl_sbm_edges = pd.read_csv(MDL_SBM_DIR / "mdl_sbm_full_edges.csv")
    mdl_sbm_nodes = pd.read_csv(MDL_SBM_DIR / "mdl_sbm_node_blocks.csv")
    mdl_sbm_pos = np.load(MDL_SBM_DIR / "mdl_sbm_positions.npy")
    mdl_sbm_cats = pd.read_csv(MDL_SBM_DIR / "mdl_sbm_weight_categories.csv")
    mdl_sbm_summary = load_json(MDL_SBM_DIR / "mdl_sbm_summary.json")

    # ---------------- panel (a) ----------------
    fig_a, ax_a = plt.subplots(figsize=(4.4, 4.4))
    draw_network_mdl(ax_a, mdl_sbm_pos, mdl_sbm_edges, mdl_sbm_nodes["block"].to_numpy(int))
    ax_a.text(0.01, 0.98, "(a)", transform=ax_a.transAxes, va="top", ha="left", fontsize=11)
    save_single_panel(fig_a, ax_a, PLOT_DIR / "fig3a_mdl_sbm_network.png", PLOT_DIR / "fig3a_mdl_sbm_network.pdf")

    # ---------------- panel (b) ----------------
    fig_b, ax_b = plt.subplots(figsize=(4.4, 4.4))
    draw_network_l1(ax_b, l1_pos, l1_edges, l1_nodes["block"].to_numpy(int))
    ax_b.text(0.01, 0.98, "(b)", transform=ax_b.transAxes, va="top", ha="left", fontsize=11)
    save_single_panel(fig_b, ax_b, PLOT_DIR / "fig3b_l1_network.png", PLOT_DIR / "fig3b_l1_network.pdf")

    # ---------------- panel (c) ----------------
    fig_c, ax_c = plt.subplots(figsize=(5.2, 2.8))
    draw_panel_c(ax_c, l1_weights, mdl_sbm_cats)
    ax_c.text(0.01, 0.98, "(c)", transform=ax_c.transAxes, va="top", ha="left", fontsize=11)
    save_single_panel(fig_c, ax_c, PLOT_DIR / "fig3c_weight_distributions.png", PLOT_DIR / "fig3c_weight_distributions.pdf")

    # ---------------- panel (d) ----------------
    fig_d, ax_d = plt.subplots(figsize=(3.0, 2.8))
    draw_panel_d(ax_d, l1_summary, mdl_summary, mdl_sbm_summary)
    ax_d.text(0.01, 0.98, "(d)", transform=ax_d.transAxes, va="top", ha="left", fontsize=11)
    save_single_panel(fig_d, ax_d, PLOT_DIR / "fig3d_cv_comparison.png", PLOT_DIR / "fig3d_cv_comparison.pdf")

    # ---------------- combined figure ----------------
    fig = plt.figure(figsize=(8.2, 6.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[2.4, 1.15], width_ratios=[1.0, 1.0], hspace=0.18, wspace=0.12)

    ax1 = fig.add_subplot(gs[0, 0])
    draw_network_mdl(ax1, mdl_sbm_pos, mdl_sbm_edges, mdl_sbm_nodes["block"].to_numpy(int))
    ax1.text(0.01, 0.98, "(a)", transform=ax1.transAxes, va="top", ha="left", fontsize=11)

    ax2 = fig.add_subplot(gs[0, 1])
    draw_network_l1(ax2, l1_pos, l1_edges, l1_nodes["block"].to_numpy(int))
    ax2.text(0.01, 0.98, "(b)", transform=ax2.transAxes, va="top", ha="left", fontsize=11)

    ax3 = fig.add_subplot(gs[1, 0])
    draw_panel_c(ax3, l1_weights, mdl_sbm_cats)
    ax3.text(0.01, 0.98, "(c)", transform=ax3.transAxes, va="top", ha="left", fontsize=11)

    ax4 = fig.add_subplot(gs[1, 1])
    draw_panel_d(ax4, l1_summary, mdl_summary, mdl_sbm_summary)
    ax4.text(0.01, 0.98, "(d)", transform=ax4.transAxes, va="top", ha="left", fontsize=11)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "fig3_reproduction_combined.png", dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(PLOT_DIR / "fig3_reproduction_combined.pdf", bbox_inches="tight")
    plt.close(fig)

    print("=" * 80)
    print("[done] plotting finished")
    print(f"[save] {PLOT_DIR}")
    print("[info] style target: PRX 2025 Fig.3-like layout")
    print("=" * 80)


if __name__ == "__main__":
    main()
