#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot the steady-state field distribution on the Tejon189 ant network.

Assumed parameters:
    beta = 1.0
    alpha / beta = 0.0015
    gamma / beta = 0.0015
    kappa = 400.0

So:
    alpha = 0.0015
    beta  = 1.0
    gamma = 0.0015

Input network CSV format:
    source,target,weight

Outputs:
    1) node-level steady-state values CSV
    2) network visualization colored by phi_infty
    3) phi vs node index plot
    4) sorted phi plot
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
CSV_PATH = "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.18Ants/tejon189_network_edges_for_simulation.csv"
OUT_DIR = "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.18Ants/results_tejon189_phi_distribution_kappa400"

BETA = 1.0
ALPHA_OVER_BETA = 0.0015
GAMMA_OVER_BETA = 0.0015
KAPPA = 400.0

ALPHA = ALPHA_OVER_BETA * BETA
GAMMA = GAMMA_OVER_BETA * BETA

DT = 0.05
MAX_STEPS = 400000
TOL = 1e-12
CHECK_EVERY = 100
MIN_STEPS = 2000

LAYOUT_SEED = 7
NODE_SIZE = 60
EDGE_WIDTH_SCALE = 0.03


# ============================================================
# Build weighted matrix from CSV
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

    # collect unique node labels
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
# Model
# ============================================================
def transition_matrix(W, phi, kappa):
    x = kappa * phi
    x = x - np.max(x)
    e = np.exp(x)
    num = W * e[None, :]
    denom = num.sum(axis=1)

    P = np.zeros_like(W)
    mask = denom > 0
    P[mask, :] = num[mask, :] / denom[mask, None]
    return P


def rhs(W, p, phi, alpha, beta, gamma, kappa):
    P = transition_matrix(W, phi, kappa)
    dp = P.T @ p - p
    dphi = alpha * (W @ phi) - beta * phi + gamma * p
    return dp, dphi


def rk4_step(W, p, phi, dt, alpha, beta, gamma, kappa):
    k1p, k1f = rhs(W, p, phi, alpha, beta, gamma, kappa)
    k2p, k2f = rhs(W, p + 0.5 * dt * k1p, phi + 0.5 * dt * k1f, alpha, beta, gamma, kappa)
    k3p, k3f = rhs(W, p + 0.5 * dt * k2p, phi + 0.5 * dt * k2f, alpha, beta, gamma, kappa)
    k4p, k4f = rhs(W, p + dt * k3p, phi + dt * k3f, alpha, beta, gamma, kappa)

    p_new = p + (dt / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
    phi_new = phi + (dt / 6.0) * (k1f + 2 * k2f + 2 * k3f + k4f)

    p_new = np.maximum(p_new, 0.0)
    s = p_new.sum()
    if s > 0:
        p_new /= s
    else:
        p_new = np.ones_like(p_new) / len(p_new)
    return p_new, phi_new


def integrate_to_steady(W, alpha, beta, gamma, kappa,
                        dt=0.05, max_steps=400000,
                        tol=1e-12, check_every=100,
                        min_steps=2000, verbose=True):
    N = W.shape[0]
    p = np.ones(N) / N
    phi = np.zeros(N)
    res = np.inf

    for step in range(1, max_steps + 1):
        p, phi = rk4_step(W, p, phi, dt, alpha, beta, gamma, kappa)

        if step % check_every == 0:
            dp_rhs, dphi_rhs = rhs(W, p, phi, alpha, beta, gamma, kappa)
            res = np.linalg.norm(dp_rhs, 1) + np.linalg.norm(dphi_rhs, 2)
            if verbose and (step % (20 * check_every) == 0 or step == check_every):
                print(f"step={step:7d}, res={res:.3e}, phi[min,max]=({phi.min():.3e}, {phi.max():.3e})")
            if step >= min_steps and res < tol:
                break

    return p, phi, step, res


# ============================================================
# Plotting
# ============================================================
def plot_network_colored_by_phi(G, phi, idx_to_label, out_path):
    plt.figure(figsize=(11, 9))
    pos = nx.spring_layout(G, seed=LAYOUT_SEED, weight="weight")

    weights = np.array([G[u][v]["weight"] for u, v in G.edges()], dtype=float)
    if len(weights) > 0:
        widths = EDGE_WIDTH_SCALE * np.sqrt(weights)
    else:
        widths = 0.6

    nodes = nx.draw_networkx_nodes(
        G, pos,
        node_size=NODE_SIZE,
        node_color=phi,
        cmap="viridis"
    )
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.35)

    # label only top 12 nodes by phi to avoid clutter
    top_idx = np.argsort(phi)[-12:][::-1]
    labels = {i: idx_to_label[i] for i in top_idx}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8)

    cbar = plt.colorbar(nodes)
    cbar.set_label(r"$\phi_\infty$")
    plt.title(rf"Tejon189 field distribution on network ($\alpha/\beta={ALPHA_OVER_BETA}$, $\gamma/\beta={GAMMA_OVER_BETA}$, $\kappa={KAPPA}$)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_phi_vs_node(phi, out_path):
    x = np.arange(len(phi))
    plt.figure(figsize=(12, 4.8))
    plt.plot(x, phi, marker="o", markersize=2.5, linewidth=1.0)
    plt.xlabel("node index")
    plt.ylabel(r"$\phi_\infty$")
    plt.title(rf"Steady field by node index ($\alpha/\beta={ALPHA_OVER_BETA}$, $\gamma/\beta={GAMMA_OVER_BETA}$, $\kappa={KAPPA}$)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_phi_sorted(phi, out_path):
    phi_sorted = np.sort(phi)[::-1]
    x = np.arange(len(phi_sorted))
    plt.figure(figsize=(12, 4.8))
    plt.plot(x, phi_sorted, marker="o", markersize=2.5, linewidth=1.0)
    plt.xlabel("rank")
    plt.ylabel(r"$\phi_\infty$ (sorted)")
    plt.title(rf"Sorted steady field ($\alpha/\beta={ALPHA_OVER_BETA}$, $\gamma/\beta={GAMMA_OVER_BETA}$, $\kappa={KAPPA}$)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


# ============================================================
# Main
# ============================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    W, G, node_labels, label_to_idx, idx_to_label = build_weight_matrix_from_csv(CSV_PATH)
    N = W.shape[0]
    M = G.number_of_edges()
    rhoW = float(np.linalg.eigvalsh(W).max())

    print("========== Tejon189 field distribution ==========")
    print(f"csv_path = {CSV_PATH}")
    print(f"N={N}, M={M}")
    print(f"rho(W) = {rhoW:.12g}")
    print(f"alpha, beta, gamma = {ALPHA}, {BETA}, {GAMMA}")
    print(f"alpha/beta = {ALPHA_OVER_BETA}")
    print(f"gamma/beta = {GAMMA_OVER_BETA}")
    print(f"kappa = {KAPPA}")
    print(f"alpha * rho(W) = {ALPHA * rhoW:.12g}")
    if BETA <= ALPHA * rhoW:
        raise ValueError("beta <= alpha * rho(W): beta I - alpha W is not safely invertible/stable.")

    p_inf, phi_inf, steps, res = integrate_to_steady(
        W, ALPHA, BETA, GAMMA, KAPPA,
        dt=DT,
        max_steps=MAX_STEPS,
        tol=TOL,
        check_every=CHECK_EVERY,
        min_steps=MIN_STEPS,
        verbose=True,
    )

    print("\n========== Converged ==========")
    print(f"steps = {steps}")
    print(f"last residual = {res:.3e}")
    print(f"sum(p_inf) = {p_inf.sum():.16f}")
    print(f"phi_inf min = {phi_inf.min():.12e}")
    print(f"phi_inf max = {phi_inf.max():.12e}")
    print(f"phi_inf mean = {phi_inf.mean():.12e}")

    df = pd.DataFrame({
        "node_index": np.arange(N),
        "node_label": node_labels,
        "p_inf": p_inf,
        "phi_inf": phi_inf,
        "weighted_degree": W.sum(axis=1),
    }).sort_values("phi_inf", ascending=False)

    csv_out = os.path.join(OUT_DIR, "tejon189_phi_distribution_kappa400.csv")
    df.to_csv(csv_out, index=False)
    print(f"[Saved] {csv_out}")

    net_pdf = os.path.join(OUT_DIR, "tejon189_phi_distribution_network_kappa400.pdf")
    plot_network_colored_by_phi(G, phi_inf, idx_to_label, net_pdf)
    print(f"[Saved] {net_pdf}")

    node_pdf = os.path.join(OUT_DIR, "tejon189_phi_vs_nodeindex_kappa400.pdf")
    plot_phi_vs_node(phi_inf, node_pdf)
    print(f"[Saved] {node_pdf}")

    sorted_pdf = os.path.join(OUT_DIR, "tejon189_phi_sorted_kappa400.pdf")
    plot_phi_sorted(phi_inf, sorted_pdf)
    print(f"[Saved] {sorted_pdf}")

    print("\nTop 10 nodes by phi_inf:")
    print(df[["node_label", "phi_inf", "p_inf", "weighted_degree"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
