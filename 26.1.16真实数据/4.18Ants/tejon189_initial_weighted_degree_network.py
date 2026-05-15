#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot the original Tejon189 ant network using the same node layout rule as in the
uploaded steady-state script, but ONLY draw the original network structure.

Node color = weighted degree, representing the structural strength of each node.

Layout rule kept the same as the original code:
    pos = nx.spring_layout(G, seed=LAYOUT_SEED, weight="weight")

Input CSV format:
    source,target,weight

Outputs:
    1) network visualization colored by weighted degree
    2) node weighted-degree table CSV
    3) node position CSV (to reuse the exact same layout later)
"""

import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# User settings
# ============================================================
CSV_PATH = "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.25Epidemic/Austin_extracted/__MACOSX/Austin/._city_network_edges.csv"
OUT_DIR = "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.25Epidemic/k_scan"

LAYOUT_SEED = 7
NODE_SIZE = 60
EDGE_WIDTH_SCALE = 0.03
TOP_LABELS = 12


# ============================================================
# Build weighted matrix / graph from CSV
# ============================================================
def build_weight_matrix_from_csv(csv_path: str):
    df = pd.read_csv(csv_path)
    required = {"source", "target", "weight"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    df = df[["source", "target", "weight"]].copy()
    df["source"] = df["source"].astype(str)
    df["target"] = df["target"].astype(str)
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)

    node_labels = sorted(set(df["source"]) | set(df["target"]))
    label_to_idx = {lab: i for i, lab in enumerate(node_labels)}
    idx_to_label = {i: lab for lab, i in label_to_idx.items()}

    N = len(node_labels)
    W = np.zeros((N, N), dtype=float)
    G = nx.Graph()
    G.add_nodes_from(range(N))

    for row in df.itertuples(index=False):
        i = label_to_idx[row.source]
        j = label_to_idx[row.target]
        w = float(row.weight)
        if i == j:
            continue
        W[i, j] += w
        W[j, i] += w

    for i in range(N):
        for j in range(i + 1, N):
            if W[i, j] > 0:
                G.add_edge(i, j, weight=W[i, j])

    return W, G, node_labels, label_to_idx, idx_to_label


# ============================================================
# Plot original network, color by weighted degree
# ============================================================
def plot_network_colored_by_weighted_degree(G, weighted_degree, idx_to_label, out_path):
    plt.figure(figsize=(11, 9))

    # SAME layout rule as the original code
    pos = nx.spring_layout(G, seed=LAYOUT_SEED, weight="weight")

    weights = np.array([G[u][v]["weight"] for u, v in G.edges()], dtype=float)
    if len(weights) > 0:
        widths = EDGE_WIDTH_SCALE * np.sqrt(weights)
    else:
        widths = 0.6

    nodes = nx.draw_networkx_nodes(
        G,
        pos,
        node_size=NODE_SIZE,
        node_color=weighted_degree,
        cmap="plasma",
    )
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.35)

    # label top nodes by weighted degree to avoid clutter
    top_idx = np.argsort(weighted_degree)[-TOP_LABELS:][::-1]
    labels = {i: idx_to_label[i] for i in top_idx}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8)

    cbar = plt.colorbar(nodes)
    cbar.set_label("weighted degree")
    plt.title("Tejon189 original ant network (node color = weighted degree)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

    return pos


# ============================================================
# Main
# ============================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    W, G, node_labels, label_to_idx, idx_to_label = build_weight_matrix_from_csv(CSV_PATH)
    N = W.shape[0]
    M = G.number_of_edges()
    rhoW = float(np.linalg.eigvalsh(W).max())

    weighted_degree = W.sum(axis=1)

    print("========== Tejon189 original network ==========")
    print(f"csv_path = {CSV_PATH}")
    print(f"N={N}, M={M}")
    print(f"rho(W) = {rhoW:.12g}")
    print(f"weighted_degree min  = {weighted_degree.min():.12g}")
    print(f"weighted_degree max  = {weighted_degree.max():.12g}")
    print(f"weighted_degree mean = {weighted_degree.mean():.12g}")

    fig_out = os.path.join(OUT_DIR, "tejon189_initial_network_colored_by_weighted_degree.pdf")
    pos = plot_network_colored_by_weighted_degree(G, weighted_degree, idx_to_label, fig_out)
    print(f"[Saved] {fig_out}")

    degree_df = pd.DataFrame({
        "node_index": np.arange(N),
        "node_label": node_labels,
        "weighted_degree": weighted_degree,
    }).sort_values("weighted_degree", ascending=False)
    degree_csv = os.path.join(OUT_DIR, "tejon189_node_weighted_degree.csv")
    degree_df.to_csv(degree_csv, index=False)
    print(f"[Saved] {degree_csv}")

    pos_df = pd.DataFrame({
        "node_index": np.arange(N),
        "node_label": node_labels,
        "x": [pos[i][0] for i in range(N)],
        "y": [pos[i][1] for i in range(N)],
        "weighted_degree": weighted_degree,
    })
    pos_csv = os.path.join(OUT_DIR, "tejon189_layout_positions_seed7.csv")
    pos_df.to_csv(pos_csv, index=False)
    print(f"[Saved] {pos_csv}")

    print("\nTop 10 nodes by weighted degree:")
    print(degree_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
