import os
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_connectome(csv_path, symmetrize=True, remove_self_loops=True):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到文件: {csv_path}")

    W = pd.read_csv(csv_path, header=None).values.astype(float)

    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"输入矩阵必须是方阵，当前 shape={W.shape}")

    W[~np.isfinite(W)] = 0.0
    W[W < 0] = 0.0

    if remove_self_loops:
        np.fill_diagonal(W, 0.0)

    if symmetrize:
        W = 0.5 * (W + W.T)

    return W


def build_graph_from_matrix(W):
    N = W.shape[0]
    G = nx.Graph()
    for i in range(N):
        G.add_node(i, label=f"ROI-{i+1}")

    for i in range(N):
        for j in range(i + 1, N):
            w = float(W[i, j])
            if w > 0:
                G.add_edge(i, j, weight=w)
    return G


def keep_top_edges(G, top_fraction=0.15):
    edges = list(G.edges(data=True))
    if not edges:
        return G.copy(), 0.0

    weights = np.array([d["weight"] for _, _, d in edges], dtype=float)
    threshold = np.quantile(weights, 1 - top_fraction)

    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v, d in edges:
        if d["weight"] >= threshold:
            H.add_edge(u, v, **d)

    isolates = list(nx.isolates(H))
    H.remove_nodes_from(isolates)
    return H, float(threshold)


def compute_node_sizes(G):
    strengths = dict(G.degree(weight="weight"))
    vals = np.array(list(strengths.values()), dtype=float)

    if len(vals) == 0:
        return {}, strengths

    vmin = vals.min()
    vmax = vals.max()
    if vmax > vmin:
        scaled = {n: 100 + 700 * (strengths[n] - vmin) / (vmax - vmin) for n in G.nodes()}
    else:
        scaled = {n: 300 for n in G.nodes()}
    return scaled, strengths


def compute_edge_widths(G):
    edges = list(G.edges(data=True))
    if not edges:
        return []

    weights = np.array([d["weight"] for _, _, d in edges], dtype=float)
    wmin = weights.min()
    wmax = weights.max()

    widths = []
    for _, _, d in edges:
        w = d["weight"]
        if wmax > wmin:
            widths.append(0.5 + 3.0 * (w - wmin) / (wmax - wmin))
        else:
            widths.append(1.5)
    return widths


def draw_network(G, out_path, title):
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        raise ValueError("图为空，无法绘制。")

    node_sizes, strengths = compute_node_sizes(G)
    edge_widths = compute_edge_widths(G)

    pos = nx.spring_layout(G, weight="weight", seed=42, k=0.45)

    plt.figure(figsize=(10, 10))
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.5)
    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=[node_sizes[n] for n in G.nodes()],
        alpha=0.9
    )

    labels = {n: G.nodes[n].get("label", str(n)) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=6)

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    strength_df = pd.DataFrame({
        "node_index_0based": list(strengths.keys()),
        "node_index_1based": [n + 1 for n in strengths.keys()],
        "node_label": [G.nodes[n].get("label", str(n)) for n in strengths.keys()],
        "strength": list(strengths.values()),
    }).sort_values("strength", ascending=False)

    return strength_df


def main():
    # ====== 改成你的本地路径即可 ======
    csv_path = "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.26Brain/sub-1_ses-1_Probabilistic-Tractography_36-Lausanne-Dilated_CountScaled.csv"
    out_dir = "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.26Brain/results_brain_network_plot"
    # ===============================

    os.makedirs(out_dir, exist_ok=True)

    W = load_connectome(csv_path)
    G_full = build_graph_from_matrix(W)

    N = W.shape[0]
    M = G_full.number_of_edges()
    rhoW = np.linalg.eigvalsh(W).max()
    positive_weights = W[W > 0]

    print("=== Brain SC network summary ===")
    print(f"N = {N}")
    print(f"M = {M}")
    print(f"connected components = {nx.number_connected_components(G_full)}")
    print(f"rho(W) = {rhoW:.10f}")
    if positive_weights.size > 0:
        print(f"min / mean / max positive weight = {positive_weights.min():.6g} / {positive_weights.mean():.6g} / {positive_weights.max():.6g}")

    # 由于原图较稠密，默认保留最强的 15% 边，图更清楚
    top_fraction = 0.15
    G_plot, threshold = keep_top_edges(G_full, top_fraction=top_fraction)

    print(f"\n[Plot graph]")
    print(f"Retained top {top_fraction*100:.1f}% strongest edges")
    print(f"weight threshold = {threshold:.6g}")
    print(f"plot nodes = {G_plot.number_of_nodes()}, plot edges = {G_plot.number_of_edges()}")

    plot_path = os.path.join(out_dir, "brain_sub1_SC_network_top15percent.png")
    strength_df = draw_network(
        G_plot,
        plot_path,
        "Brain SC network (top 15% strongest edges)"
    )
    print(f"[Saved] {plot_path}")

    strength_csv = os.path.join(out_dir, "brain_sub1_SC_network_top15percent_node_strength.csv")
    strength_df.to_csv(strength_csv, index=False)
    print(f"[Saved] {strength_csv}")

    matrix_heatmap = os.path.join(out_dir, "brain_sub1_SC_matrix_heatmap.png")
    plt.figure(figsize=(7, 6))
    plt.imshow(W, aspect="auto")
    plt.colorbar(label="CountScaled weight")
    plt.title("SC matrix heatmap")
    plt.xlabel("ROI index")
    plt.ylabel("ROI index")
    plt.tight_layout()
    plt.savefig(matrix_heatmap, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {matrix_heatmap}")

    print("\nTop 10 nodes by weighted degree:")
    print(strength_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
