#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulate the steady-state field distribution on the brain SC network for:
    alpha/beta = 3
    gamma/beta = 3
    kappa = 0.8

Input:
    sub-1_ses-1_Probabilistic-Tractography_36-Lausanne-Dilated_CountScaled.csv

Model:
    dphi/dt = alpha * W phi - beta * phi + gamma * p
    dp/dt   = P(phi)^T p - p

where
    P_ij(phi) = W_ij exp(kappa * phi_j) / sum_l W_il exp(kappa * phi_l)

The code solves the nonlinear steady state:
    p = stationary_distribution(P(phi))
    phi = (beta I - alpha W)^(-1) gamma p

and saves:
    1) field distribution CSV
    2) summary JSON
    3) field distribution by ROI index
    4) ranked field distribution
    5) network visualization colored by phi
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

import matplotlib
# In PyCharm on macOS, TkAgg usually opens figures.
# If this causes backend problems, change to "Agg" and figures will only be saved.
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


# ============================================================
# 0) User settings
# ============================================================

BRAIN_CONNECTOME_CSV = Path(
    "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.26Brain/"
    "sub-1_ses-1_Probabilistic-Tractography_36-Lausanne-Dilated_CountScaled.csv"
)

OUT_DIR = Path(
    "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.26Brain/"
    "results_alpha3_gamma3_kappa0p8"
)

# Dimensionless parameters
BETA = 1.0
ALPHA_OVER_BETA = 3.0
GAMMA_OVER_BETA = 3.0
KAPPA = 0.8

# Dimensional parameters after fixing beta = 1
ALPHA = ALPHA_OVER_BETA * BETA
GAMMA = GAMMA_OVER_BETA * BETA


# ============================================================
# 1) Load SC matrix
# ============================================================

def load_connectome_matrix(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot find connectome CSV file: {csv_path}")

    W = pd.read_csv(csv_path, header=None).values.astype(float)

    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"Connectome must be a square matrix, got shape={W.shape}")

    # Clean matrix
    W[~np.isfinite(W)] = 0.0
    W[W < 0] = 0.0
    np.fill_diagonal(W, 0.0)

    # The probabilistic tractography matrix is usually symmetric.
    # Symmetrize defensively.
    W = 0.5 * (W + W.T)

    return W


def build_graph_from_W(W):
    G = nx.from_numpy_array(W)
    zero_edges = [
        (u, v)
        for u, v, d in list(G.edges(data=True))
        if float(d.get("weight", 0.0)) <= 0.0
    ]
    G.remove_edges_from(zero_edges)
    return G


# ============================================================
# 2) Nonlinear model
# ============================================================

def transition_matrix(W, phi, kappa):
    """
    Build row-stochastic transition matrix P(phi).

    P_ij(phi) = W_ij exp(kappa * phi_j) / sum_l W_il exp(kappa * phi_l)

    Uses row-wise max subtraction to avoid overflow.
    """
    N = W.shape[0]
    P = np.zeros_like(W, dtype=float)
    x_all = kappa * phi

    for i in range(N):
        nbr = W[i, :] > 0
        if not np.any(nbr):
            # Isolated node fallback. Should not happen for this brain network.
            P[i, i] = 1.0
            continue

        x = x_all[nbr]
        x = x - np.max(x)
        weights = W[i, nbr] * np.exp(x)
        denom = weights.sum()

        if denom > 0 and np.isfinite(denom):
            P[i, nbr] = weights / denom
        else:
            # Defensive fallback.
            P[i, nbr] = 1.0 / np.count_nonzero(nbr)

    return P


def stationary_distribution(P, tol=1e-14, max_iter=200000):
    """
    For a row-stochastic P, find p satisfying:
        P.T @ p = p, sum(p)=1

    Uses power iteration.
    """
    N = P.shape[0]
    p = np.ones(N) / N

    for it in range(1, max_iter + 1):
        p_new = P.T @ p
        p_new[p_new < 0] = 0.0
        p_new = p_new / p_new.sum()

        diff = np.linalg.norm(p_new - p, 1)
        p = p_new

        if diff < tol:
            return p, it, diff

    return p, max_iter, diff


def solve_nonlinear_steady_state(
    W,
    alpha,
    beta,
    gamma,
    kappa,
    damping=0.25,
    tol=1e-13,
    max_iter=50000,
    verbose=True,
):
    """
    Solve the nonlinear steady-state system by damped fixed-point iteration:

        p(phi) = stationary distribution of P(phi)
        phi    = solve((beta I - alpha W) phi = gamma p)

    This avoids long RK4 integration and is efficient for parameter scans / steady-state plots.
    """
    N = W.shape[0]
    A = beta * np.eye(N) - alpha * W

    # Initial condition: unbiased walker, corresponding field
    p = np.ones(N) / N
    phi = np.linalg.solve(A, gamma * p)

    last_diff = np.inf

    for it in range(1, max_iter + 1):
        P = transition_matrix(W, phi, kappa)
        p_star, p_power_iters, p_power_diff = stationary_distribution(P)
        phi_star = np.linalg.solve(A, gamma * p_star)

        # Damped update improves convergence when kappa is not tiny.
        p_new = (1.0 - damping) * p + damping * p_star
        phi_new = (1.0 - damping) * phi + damping * phi_star

        p_new[p_new < 0] = 0.0
        p_new = p_new / p_new.sum()

        last_diff = np.linalg.norm(phi_new - phi, 2) + np.linalg.norm(p_new - p, 1)

        p, phi = p_new, phi_new

        if verbose and (it == 1 or it % 100 == 0):
            print(f"[fixed-point] iter={it:6d}, diff={last_diff:.3e}")

        if last_diff < tol:
            break

    # Final residuals
    P_final = transition_matrix(W, phi, kappa)
    dp_residual = np.linalg.norm(P_final.T @ p - p, 1)
    dphi_residual = np.linalg.norm(alpha * (W @ phi) - beta * phi + gamma * p, 2)

    return {
        "p": p,
        "phi": phi,
        "P": P_final,
        "iterations": it,
        "last_step_diff": last_diff,
        "dp_residual_L1": dp_residual,
        "dphi_residual_L2": dphi_residual,
    }


# ============================================================
# 3) Weak-kappa first-order theory, for reference only
# ============================================================

def weak_kappa_theory(W, alpha, beta, gamma, kappa):
    """
    Compute first-order weak-kappa approximation:

        phi_th = phi0 + kappa * phi1

    This is included only as a diagnostic/reference.
    For kappa=0.8 and gamma/beta=3, Lambda=kappa*gamma/beta=2.4,
    so the weak-kappa approximation is generally not expected to be accurate.
    """
    N = W.shape[0]
    s = W.sum(axis=1)

    if np.any(s <= 0):
        raise ValueError("The network has isolated nodes. Cannot build P0 by row-normalization.")

    P0 = W / s[:, None]
    pi = s / s.sum()

    A = beta * np.eye(N) - alpha * W
    phi0 = np.linalg.solve(A, gamma * pi)

    Phi0 = np.diag(phi0)
    barPhi0 = np.diag(P0 @ phi0)
    DeltaP0 = P0 @ Phi0 - barPhi0 @ P0

    L = np.eye(N) - P0.T
    b = DeltaP0.T @ pi

    # Augmented system: solve (I-P0.T) delta_p = b with sum(delta_p)=0
    A_aug = np.block([
        [L, pi.reshape(-1, 1)],
        [np.ones((1, N)), np.zeros((1, 1))]
    ])
    rhs_aug = np.concatenate([b, [0.0]])

    sol = np.linalg.solve(A_aug, rhs_aug)
    delta_p = sol[:N]

    phi1 = np.linalg.solve(A, gamma * delta_p)
    p_th = pi + kappa * delta_p
    phi_th = phi0 + kappa * phi1

    return {
        "pi": pi,
        "phi0": phi0,
        "delta_p": delta_p,
        "phi1": phi1,
        "p_th": p_th,
        "phi_th": phi_th,
    }


# ============================================================
# 4) Plotting
# ============================================================

def plot_field_by_roi(df_by_index, out_dir):
    plt.figure(figsize=(10, 4.8))
    plt.plot(
        df_by_index["node_index_1based"],
        df_by_index["phi_inf_num"],
        marker="o",
        markersize=3.5,
        linewidth=1.2,
    )
    plt.xlabel("ROI index")
    plt.ylabel(r"steady field $\phi_\infty$")
    plt.title(r"Field distribution: $\alpha/\beta=3,\ \gamma/\beta=3,\ \kappa=0.8$")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    png = out_dir / "field_distribution_by_roi_index_alpha3_gamma3_kappa0p8.png"
    pdf = out_dir / "field_distribution_by_roi_index_alpha3_gamma3_kappa0p8.pdf"
    plt.savefig(png, dpi=220, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    print("[Saved]", png)
    print("[Saved]", pdf)


def plot_ranked_field(df_ranked, out_dir):
    plt.figure(figsize=(10, 4.8))
    plt.plot(
        np.arange(1, len(df_ranked) + 1),
        df_ranked["phi_inf_num"].values,
        marker="o",
        markersize=3.5,
        linewidth=1.2,
    )
    plt.xlabel("rank by field value")
    plt.ylabel(r"steady field $\phi_\infty$")
    plt.title(r"Ranked field distribution: $\alpha/\beta=3,\ \gamma/\beta=3,\ \kappa=0.8$")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    png = out_dir / "field_distribution_ranked_alpha3_gamma3_kappa0p8.png"
    pdf = out_dir / "field_distribution_ranked_alpha3_gamma3_kappa0p8.pdf"
    plt.savefig(png, dpi=220, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    print("[Saved]", png)
    print("[Saved]", pdf)


def plot_network_field_map(G, phi, out_dir):
    """
    Draw network with node color and node size encoding phi.
    """
    layout_graph = nx.Graph()
    layout_graph.add_nodes_from(G.nodes())

    for u, v, d in G.edges(data=True):
        # sqrt transform prevents very strong edges from dominating layout too much
        layout_graph.add_edge(u, v, weight=np.sqrt(float(d["weight"])))

    pos = nx.spring_layout(layout_graph, seed=11, iterations=500, weight="weight")

    phi_min = float(phi.min())
    phi_max = float(phi.max())
    phi_norm = (phi - phi_min) / (phi_max - phi_min + 1e-300)
    node_sizes = 35 + 500 * (phi_norm ** 1.4)

    edge_weights = np.array([float(d["weight"]) for _, _, d in G.edges(data=True)])
    log_edges = np.log10(edge_weights + 1e-8)
    lo, hi = log_edges.min(), log_edges.max()

    edge_widths = []
    for _, _, d in G.edges(data=True):
        t = (np.log10(float(d["weight"]) + 1e-8) - lo) / (hi - lo + 1e-300)
        edge_widths.append(0.15 + 1.2 * t)

    plt.figure(figsize=(9, 8))
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.10, edge_color="gray")
    nodes = nx.draw_networkx_nodes(
        G,
        pos,
        node_size=node_sizes,
        node_color=phi,
        cmap="viridis",
        linewidths=0.3,
        edgecolors="white",
    )
    plt.colorbar(nodes, label=r"steady field $\phi_\infty$")
    plt.title(r"Brain SC field map: $\alpha/\beta=3,\ \gamma/\beta=3,\ \kappa=0.8$")
    plt.axis("off")
    plt.tight_layout()

    png = out_dir / "network_field_map_alpha3_gamma3_kappa0p8.png"
    pdf = out_dir / "network_field_map_alpha3_gamma3_kappa0p8.pdf"
    plt.savefig(png, dpi=220, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    print("[Saved]", png)
    print("[Saved]", pdf)


# ============================================================
# 5) Main
# ============================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== Brain SC field simulation ==========")
    print("connectome:", BRAIN_CONNECTOME_CSV)
    print("out_dir   :", OUT_DIR)
    print(f"alpha/beta={ALPHA_OVER_BETA}, gamma/beta={GAMMA_OVER_BETA}, kappa={KAPPA}")
    print(f"beta={BETA}, alpha={ALPHA}, gamma={GAMMA}")

    W = load_connectome_matrix(BRAIN_CONNECTOME_CSV)
    G = build_graph_from_W(W)
    N = W.shape[0]

    rho_W = float(np.linalg.eigvalsh(W).max())
    alpha_beta_stability_upper = 1.0 / rho_W
    normalized_alpha = ALPHA_OVER_BETA * rho_W
    Lambda = KAPPA * GAMMA_OVER_BETA

    print("\n[Network summary]")
    print(f"N={N}, M={G.number_of_edges()}, connected_components={nx.number_connected_components(G)}")
    print(f"rho(W)={rho_W:.12g}")
    print(f"stability condition: alpha/beta < {alpha_beta_stability_upper:.12g}")
    print(f"(alpha/beta)*rho(W)={normalized_alpha:.12g}")
    print(f"Lambda = kappa * gamma/beta = {Lambda:.12g}")

    if normalized_alpha >= 1.0:
        raise ValueError(
            "Unstable field regime: (alpha/beta)*rho(W) >= 1. "
            "The matrix beta I - alpha W is singular/unstable."
        )

    result = solve_nonlinear_steady_state(
        W,
        ALPHA,
        BETA,
        GAMMA,
        KAPPA,
        damping=0.25,
        tol=1e-13,
        max_iter=50000,
        verbose=True,
    )

    p_inf = result["p"]
    phi_inf = result["phi"]

    # weak-kappa diagnostic
    theory = weak_kappa_theory(W, ALPHA, BETA, GAMMA, KAPPA)
    phi_th = theory["phi_th"]
    p_th = theory["p_th"]
    phi_error = float(np.linalg.norm(phi_inf - phi_th, 2))
    phi_rel_error = float(phi_error / (np.linalg.norm(phi_inf, 2) + 1e-300))

    strength = W.sum(axis=1)
    node_labels = [f"ROI-{i + 1}" for i in range(N)]

    df = pd.DataFrame({
        "node_index_0based": np.arange(N),
        "node_index_1based": np.arange(1, N + 1),
        "node_label": node_labels,
        "strength": strength,
        "p_inf_num": p_inf,
        "phi_inf_num": phi_inf,
        "p_weak_kappa_theory": p_th,
        "phi_weak_kappa_theory": phi_th,
        "p_num_minus_theory": p_inf - p_th,
        "phi_num_minus_theory": phi_inf - phi_th,
    })

    df["phi_rank_desc"] = df["phi_inf_num"].rank(ascending=False, method="min").astype(int)
    df["p_rank_desc"] = df["p_inf_num"].rank(ascending=False, method="min").astype(int)

    df_ranked = df.sort_values("phi_inf_num", ascending=False).reset_index(drop=True)
    df_by_index = df.sort_values("node_index_1based").reset_index(drop=True)

    csv_out = OUT_DIR / "alpha3_gamma3_kappa0p8_field_distribution.csv"
    df_ranked.to_csv(csv_out, index=False)
    print("[Saved]", csv_out)

    summary = {
        "N": int(N),
        "M": int(G.number_of_edges()),
        "connected_components": int(nx.number_connected_components(G)),
        "beta": float(BETA),
        "alpha_over_beta": float(ALPHA_OVER_BETA),
        "gamma_over_beta": float(GAMMA_OVER_BETA),
        "kappa": float(KAPPA),
        "alpha": float(ALPHA),
        "gamma": float(GAMMA),
        "rho_W": rho_W,
        "alpha_over_beta_stability_upper": alpha_beta_stability_upper,
        "alpha_over_beta_times_rho_W": normalized_alpha,
        "Lambda_kappa_gamma_over_beta": Lambda,
        "fixed_point_iterations": int(result["iterations"]),
        "fixed_point_last_step_diff": float(result["last_step_diff"]),
        "random_walk_residual_L1": float(result["dp_residual_L1"]),
        "field_residual_L2": float(result["dphi_residual_L2"]),
        "phi_min": float(phi_inf.min()),
        "phi_max": float(phi_inf.max()),
        "phi_mean": float(phi_inf.mean()),
        "phi_std": float(phi_inf.std()),
        "p_min": float(p_inf.min()),
        "p_max": float(p_inf.max()),
        "weak_kappa_reference_phi_L2_error": phi_error,
        "weak_kappa_reference_phi_relative_L2_error": phi_rel_error,
        "note": (
            "The weak-kappa error is reported only for reference. "
            "For kappa=0.8 and gamma/beta=3, Lambda=2.4, which is outside the weak-kappa regime."
        ),
    }

    json_out = OUT_DIR / "alpha3_gamma3_kappa0p8_summary.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("[Saved]", json_out)

    print("\n[Top 15 nodes by steady field phi]")
    cols = ["node_index_1based", "node_label", "phi_inf_num", "p_inf_num", "strength", "phi_rank_desc"]
    print(df_ranked[cols].head(15).to_string(index=False))

    print("\n[Summary]")
    for k, v in summary.items():
        print(f"{k}: {v}")

    plot_field_by_roi(df_by_index, OUT_DIR)
    plot_ranked_field(df_ranked, OUT_DIR)
    plot_network_field_map(G, phi_inf, OUT_DIR)

    # Show figures interactively if using TkAgg
    plt.show()


if __name__ == "__main__":
    main()
