#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute and plot the steady-state field distribution on the directed Austin
commuting network.

Network definition used here:
  - directed commuting matrix W
  - W[i, j] = S000 commuters from origin i to destination j
  - rows with origin == destination are removed, so self-loops are not edges
  - no symmetrization is applied

Model:
  beta = 1
  alpha / beta = 0.0003  -> alpha = 0.0003
  gamma / beta = 0.0003  -> gamma = 0.0003
  kappa = 30000

Steady state:
  p = stationary distribution of P(phi)
  phi = (beta I - alpha W)^(-1) gamma p

Walker transition:
  P_ij(phi) = W_ij exp(kappa * phi_j) / sum_l W_il exp(kappa * phi_l)

Outputs:
  - directed W matrix as NPY
  - node table with p_infty and phi_infty
  - edge table used for plotting
  - field distribution figures
  - run metadata JSON
"""

import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import networkx as nx
    HAS_NETWORKX = True
except Exception:
    HAS_NETWORKX = False

try:
    from scipy.linalg import lu_factor, lu_solve
    HAS_SCIPY_LU = True
except Exception:
    HAS_SCIPY_LU = False


# ============================================================
# User settings
# ============================================================

CITY_EDGE_CSV = (
    "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.25Epidemic/"
    "Austin_extracted/Austin/city_network_edges.csv"
)

OUT_DIR = (
    "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.25Epidemic/"
    "results_city_directed_phi_alpha_gamma_0p0003_kappa30000"
)

BETA = 1.0
ALPHA_OVER_BETA = 3.0e-4
GAMMA_OVER_BETA = 3.0e-4
KAPPA_TARGET = 30000.0

# Fixed-point settings. For kappa=30000 the nonlinear transition can be sharp,
# so continuation in kappa is used for stability.
FIXED_POINT_TOL = 1e-11
FIXED_POINT_MAX_ITER = 8000
FIXED_POINT_DAMPING = 0.5

# Continuation schedule for kappa. The solver uses the previous solution as the
# initial condition for the next kappa value.
KAPPA_CONTINUATION = [0.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 20000.0, 30000.0]

# Plot settings. The full directed graph is very dense, so only the strongest
# edges are drawn as a background. The field values are computed on the full W.
MAX_EDGES_TO_DRAW = 2500
EDGE_ALPHA = 0.12
NODE_SIZE_MIN = 35
NODE_SIZE_MAX = 280
TOP_LABEL_COUNT = 12
RANDOM_SEED_FOR_LAYOUT = 1


# ============================================================
# Utility functions
# ============================================================

def find_existing_csv(path_string: str) -> Path:
    """Use the absolute path if it exists; otherwise try same-folder fallback."""
    path = Path(path_string)
    if path.exists():
        return path
    fallback = Path(__file__).resolve().parent / "city_network_edges.csv"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        "Cannot find city_network_edges.csv.\n"
        f"Configured path: {path}\n"
        f"Fallback path:   {fallback}\n"
        "Please edit CITY_EDGE_CSV at the top of this script."
    )


def load_directed_commuting_matrix(csv_path: str):
    """
    Build directed matrix W from origin, destination, S000.
    Self-loops are dropped; W is not symmetrized.
    """
    csv_path = find_existing_csv(csv_path)
    df = pd.read_csv(csv_path)

    required = {"origin", "destination", "S000"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    df = df[["origin", "destination", "S000"]].copy()
    df["origin"] = df["origin"].astype(str)
    df["destination"] = df["destination"].astype(str)
    df["S000"] = pd.to_numeric(df["S000"], errors="coerce").fillna(0.0)

    raw_rows = len(df)
    positive_rows = int((df["S000"] > 0).sum())
    self_rows = int(((df["origin"] == df["destination"]) & (df["S000"] > 0)).sum())

    # Exclude self-loops and zero/nonpositive edges.
    df_edges = df[(df["origin"] != df["destination"]) & (df["S000"] > 0)].copy()

    node_ids = sorted(set(df["origin"]).union(set(df["destination"])))
    node_to_idx = {node: i for i, node in enumerate(node_ids)}
    N = len(node_ids)
    W = np.zeros((N, N), dtype=float)

    for row in df_edges.itertuples(index=False):
        i = node_to_idx[row.origin]
        j = node_to_idx[row.destination]
        W[i, j] += float(row.S000)

    np.fill_diagonal(W, 0.0)
    stats = {
        "csv_path": str(csv_path),
        "raw_rows": raw_rows,
        "raw_positive_rows": positive_rows,
        "self_loop_positive_rows_dropped": self_rows,
        "directed_edges_positive_after_dropping_selfloops": int(np.count_nonzero(W > 0)),
    }
    return W, node_ids, stats


def spectral_radius_general(W: np.ndarray) -> float:
    vals = np.linalg.eigvals(W)
    return float(np.max(np.abs(vals)))


def row_normalized_transition_base(W: np.ndarray):
    out_strength = W.sum(axis=1)
    if np.any(out_strength <= 0):
        bad = np.where(out_strength <= 0)[0]
        raise ValueError(
            "Some nodes have zero out-strength, so P0 cannot be row-normalized. "
            f"First bad indices: {bad[:20]}"
        )
    return W / out_strength[:, None]


def stationary_distribution_lstsq(P: np.ndarray):
    """Solve P.T p = p, sum p = 1 by augmented least squares."""
    N = P.shape[0]
    A = np.vstack([P.T - np.eye(N), np.ones((1, N))])
    b = np.zeros(N + 1)
    b[-1] = 1.0
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    p = np.real(p)
    p[p < 0.0] = 0.0
    s = p.sum()
    if s <= 0.0 or not np.isfinite(s):
        p = np.ones(N) / N
    else:
        p /= s
    return p


def transition_matrix(W: np.ndarray, phi: np.ndarray, kappa: float):
    """
    P_ij(phi) = W_ij exp(kappa phi_j) / sum_l W_il exp(kappa phi_l).
    Numerically stable row-wise implementation.
    """
    N = W.shape[0]
    P = np.zeros_like(W, dtype=float)
    x = kappa * phi

    for i in range(N):
        cols = np.where(W[i, :] > 0.0)[0]
        if cols.size == 0:
            continue
        xi = x[cols]
        xi = xi - np.max(xi)
        weights = W[i, cols] * np.exp(xi)
        denom = weights.sum()
        if denom > 0.0 and np.isfinite(denom):
            P[i, cols] = weights / denom

    return P


def solve_A_factory(A: np.ndarray):
    """Return a fast linear solver for A x = b."""
    if HAS_SCIPY_LU:
        lu, piv = lu_factor(A)
        return lambda b: lu_solve((lu, piv), b)
    return lambda b: np.linalg.solve(A, b)


def weak_kappa_theory_directed(W: np.ndarray, alpha: float, beta: float, gamma: float, solve_A):
    """
    First-order weak-kappa theory for directed W.
    For directed P0, pi is solved from P0.T pi = pi.
    """
    N = W.shape[0]
    P0 = row_normalized_transition_base(W)
    pi = stationary_distribution_lstsq(P0)

    phi0 = solve_A(gamma * pi)

    Phi0 = np.diag(phi0)
    bar_phi0 = P0 @ phi0
    barPhi0 = np.diag(bar_phi0)
    DeltaP0 = P0 @ Phi0 - barPhi0 @ P0

    L = np.eye(N) - P0.T
    b = DeltaP0.T @ pi

    # Augmented system imposes sum(delta_p)=0.
    A_aug = np.block([
        [L, np.ones((N, 1))],
        [np.ones((1, N)), np.zeros((1, 1))],
    ])
    rhs_aug = np.concatenate([b, np.array([0.0])])
    sol = np.linalg.solve(A_aug, rhs_aug)
    delta_p = sol[:N]
    phi1 = solve_A(gamma * delta_p)

    return P0, pi, phi0, delta_p, phi1


def nonlinear_steady_state(
    W: np.ndarray,
    gamma: float,
    kappa: float,
    solve_A,
    phi_init=None,
    p_init=None,
    tol=1e-11,
    max_iter=8000,
    damping=0.5,
):
    """Fixed-point iteration for the nonlinear steady state."""
    N = W.shape[0]
    if phi_init is None or p_init is None:
        P0 = row_normalized_transition_base(W)
        p = stationary_distribution_lstsq(P0)
        phi = solve_A(gamma * p)
    else:
        phi = np.array(phi_init, dtype=float).copy()
        p = np.array(p_init, dtype=float).copy()
        p[p < 0.0] = 0.0
        p /= p.sum()

    last_diff = np.inf
    for it in range(1, max_iter + 1):
        P = transition_matrix(W, phi, kappa)
        p_new = stationary_distribution_lstsq(P)
        phi_new = solve_A(gamma * p_new)

        phi_next = (1.0 - damping) * phi + damping * phi_new
        p_next = (1.0 - damping) * p + damping * p_new
        p_next[p_next < 0.0] = 0.0
        ps = p_next.sum()
        if ps <= 0.0 or not np.isfinite(ps):
            p_next = p_new
        else:
            p_next /= ps

        last_diff = max(
            np.linalg.norm(phi_next - phi, ord=2),
            np.linalg.norm(p_next - p, ord=1),
        )
        phi, p = phi_next, p_next

        if last_diff < tol:
            return p, phi, it, last_diff, True

    return p, phi, max_iter, last_diff, False


def solve_with_kappa_continuation(W, gamma, solve_A):
    """Solve successively for increasing kappa values."""
    phi = None
    p = None
    history = []

    # Ensure target appears once at the end.
    schedule = []
    for k in KAPPA_CONTINUATION:
        if k <= KAPPA_TARGET and k not in schedule:
            schedule.append(float(k))
    if KAPPA_TARGET not in schedule:
        schedule.append(float(KAPPA_TARGET))

    for kappa in schedule:
        p, phi, iters, diff, conv = nonlinear_steady_state(
            W=W,
            gamma=gamma,
            kappa=kappa,
            solve_A=solve_A,
            phi_init=phi,
            p_init=p,
            tol=FIXED_POINT_TOL,
            max_iter=FIXED_POINT_MAX_ITER,
            damping=FIXED_POINT_DAMPING,
        )
        history.append({
            "kappa": float(kappa),
            "iterations": int(iters),
            "final_diff": float(diff),
            "converged": bool(conv),
            "phi_min": float(np.min(phi)),
            "phi_max": float(np.max(phi)),
            "phi_l2": float(np.linalg.norm(phi, 2)),
        })
        print(
            f"  continuation kappa={kappa:g}: converged={conv}, "
            f"iters={iters}, diff={diff:.3e}, "
            f"phi[min,max]=({np.min(phi):.6e}, {np.max(phi):.6e})"
        )
        if not conv:
            print("  [WARN] Fixed-point iteration did not reach the requested tolerance.")

    return p, phi, history


def make_layout(W: np.ndarray, node_ids, out_dir: str):
    """Create or load a deterministic layout."""
    layout_path = Path(out_dir) / "city_directed_layout.csv"
    if layout_path.exists():
        lay = pd.read_csv(layout_path)
        return {str(r.node_id): np.array([r.x, r.y], dtype=float) for r in lay.itertuples(index=False)}

    N = W.shape[0]
    if HAS_NETWORKX:
        G = nx.DiGraph()
        for node in node_ids:
            G.add_node(str(node))

        rows, cols = np.where(W > 0.0)
        weights = W[rows, cols]
        if len(weights) > MAX_EDGES_TO_DRAW:
            keep = np.argsort(weights)[-MAX_EDGES_TO_DRAW:]
            rows, cols, weights = rows[keep], cols[keep], weights[keep]

        for i, j, w in zip(rows, cols, weights):
            G.add_edge(str(node_ids[i]), str(node_ids[j]), weight=float(w))

        pos = nx.spring_layout(G, seed=RANDOM_SEED_FOR_LAYOUT, weight="weight", iterations=250)
        layout_df = pd.DataFrame({
            "node_id": list(pos.keys()),
            "x": [pos[k][0] for k in pos],
            "y": [pos[k][1] for k in pos],
        })
    else:
        theta = np.linspace(0, 2 * np.pi, N, endpoint=False)
        pos = {str(node_ids[i]): np.array([np.cos(theta[i]), np.sin(theta[i])]) for i in range(N)}
        layout_df = pd.DataFrame({
            "node_id": [str(n) for n in node_ids],
            "x": [pos[str(n)][0] for n in node_ids],
            "y": [pos[str(n)][1] for n in node_ids],
        })

    layout_df.to_csv(layout_path, index=False)
    print(f"[Saved] {layout_path}")
    return {str(r.node_id): np.array([r.x, r.y], dtype=float) for r in layout_df.itertuples(index=False)}


def plot_field_network(W, node_ids, phi, p, out_dir):
    """Plot nodes colored by phi on a sparse background of strongest edges."""
    pos = make_layout(W, node_ids, out_dir)
    rows, cols = np.where(W > 0.0)
    weights = W[rows, cols]
    if len(weights) > MAX_EDGES_TO_DRAW:
        keep = np.argsort(weights)[-MAX_EDGES_TO_DRAW:]
        rows, cols, weights = rows[keep], cols[keep], weights[keep]

    # Node sizes from stationary probability, robustly scaled.
    p_safe = np.asarray(p, dtype=float)
    p_lo, p_hi = np.quantile(p_safe, [0.05, 0.98])
    if p_hi <= p_lo:
        sizes = np.full_like(p_safe, 80.0)
    else:
        z = np.clip((p_safe - p_lo) / (p_hi - p_lo), 0, 1)
        sizes = NODE_SIZE_MIN + z * (NODE_SIZE_MAX - NODE_SIZE_MIN)

    xs = np.array([pos[str(n)][0] for n in node_ids])
    ys = np.array([pos[str(n)][1] for n in node_ids])

    plt.figure(figsize=(11, 9))

    # Draw strongest directed edges as faint gray lines.
    if len(weights) > 0:
        w_scaled = weights / np.max(weights)
        for i, j, ws in zip(rows, cols, w_scaled):
            x0, y0 = xs[i], ys[i]
            x1, y1 = xs[j], ys[j]
            plt.plot([x0, x1], [y0, y1], linewidth=0.2 + 1.2 * ws, alpha=EDGE_ALPHA, color="0.55")

    sc = plt.scatter(
        xs,
        ys,
        c=phi,
        s=sizes,
        cmap="viridis",
        edgecolors="black",
        linewidths=0.25,
        zorder=3,
    )
    cb = plt.colorbar(sc)
    cb.set_label(r"steady field $\phi_\infty$")

    # Label top phi nodes.
    top_idx = np.argsort(phi)[-TOP_LABEL_COUNT:][::-1]
    for rank, idx in enumerate(top_idx, start=1):
        plt.text(
            xs[idx],
            ys[idx],
            f"{rank}",
            fontsize=8,
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            zorder=4,
        )

    plt.title(
        "Directed Austin commuting network: steady field distribution\n"
        + rf"$\alpha/\beta={ALPHA_OVER_BETA:g}$, $\gamma/\beta={GAMMA_OVER_BETA:g}$, $\kappa={KAPPA_TARGET:g}$"
    )
    plt.axis("off")
    plt.tight_layout()

    png = Path(out_dir) / "phi_distribution_network_directed_alpha_gamma_0p0003_kappa30000.png"
    pdf = Path(out_dir) / "phi_distribution_network_directed_alpha_gamma_0p0003_kappa30000.pdf"
    plt.savefig(png, dpi=300, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {png}")
    print(f"[Saved] {pdf}")


def plot_phi_rank(phi, node_ids, out_dir):
    order = np.argsort(phi)[::-1]
    plt.figure(figsize=(9, 5))
    plt.plot(np.arange(1, len(phi) + 1), phi[order], marker="o", markersize=2.5, linewidth=1.0)
    plt.xlabel("node rank by field value")
    plt.ylabel(r"steady field $\phi_\infty$")
    plt.title("Ranked steady-state field values")
    plt.tight_layout()
    out = Path(out_dir) / "phi_rank_curve_directed_alpha_gamma_0p0003_kappa30000.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {out}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    alpha = ALPHA_OVER_BETA * BETA
    beta = BETA
    gamma = GAMMA_OVER_BETA * BETA

    print("\n========== Directed Austin steady field computation ==========")
    print(f"beta = {beta:g}")
    print(f"alpha/beta = {ALPHA_OVER_BETA:g}, alpha = {alpha:g}")
    print(f"gamma/beta = {GAMMA_OVER_BETA:g}, gamma = {gamma:g}")
    print(f"kappa target = {KAPPA_TARGET:g}")

    W, node_ids, load_stats = load_directed_commuting_matrix(CITY_EDGE_CSV)
    N = W.shape[0]
    out_strength = W.sum(axis=1)
    in_strength = W.sum(axis=0)
    rho_W = spectral_radius_general(W)
    stable_bound = 1.0 / rho_W
    alpha_rho = ALPHA_OVER_BETA * rho_W

    print("W source:", load_stats["csv_path"])
    print("out_dir :", OUT_DIR)
    print(f"N={N}, directed_edges={np.count_nonzero(W > 0)}")
    print(f"raw positive rows={load_stats['raw_positive_rows']}, self-loop rows dropped={load_stats['self_loop_positive_rows_dropped']}")
    print(f"out-strength: min={out_strength.min():.6g}, mean={out_strength.mean():.6g}, max={out_strength.max():.6g}")
    print(f"in-strength : min={in_strength.min():.6g}, mean={in_strength.mean():.6g}, max={in_strength.max():.6g}")
    print(f"rho(W) = {rho_W:.12g}")
    print(f"Spectral stability condition: alpha/beta < {stable_bound:.12g}")
    print(f"(alpha/beta)*rho(W) = {alpha_rho:.12g}")

    if alpha_rho >= 1.0:
        raise RuntimeError(
            "The chosen alpha/beta is outside the spectral stability region: "
            f"(alpha/beta)*rho(W)={alpha_rho}."
        )

    A_field = beta * np.eye(N) - alpha * W
    cond_A = float(np.linalg.cond(A_field))
    print(f"cond(beta I - alpha W) = {cond_A:.6e}")
    solve_A = solve_A_factory(A_field)

    print("\nComputing weak-kappa reference solution...")
    P0, pi, phi0, delta_p, phi1 = weak_kappa_theory_directed(W, alpha, beta, gamma, solve_A)
    phi_theory = phi0 + KAPPA_TARGET * phi1

    print("\nSolving nonlinear steady state with kappa continuation...")
    p_inf, phi_inf, continuation_history = solve_with_kappa_continuation(W, gamma, solve_A)

    err_l2 = float(np.linalg.norm(phi_inf - phi_theory, 2))
    err_linf = float(np.linalg.norm(phi_inf - phi_theory, np.inf))
    print("\n========== Field summary ==========")
    print(f"phi_min  = {phi_inf.min():.12e}")
    print(f"phi_mean = {phi_inf.mean():.12e}")
    print(f"phi_max  = {phi_inf.max():.12e}")
    print(f"phi_std  = {phi_inf.std():.12e}")
    print(f"p_min    = {p_inf.min():.12e}")
    print(f"p_max    = {p_inf.max():.12e}")
    print(f"weak-kappa theory error at kappa={KAPPA_TARGET:g}: L2={err_l2:.12e}, Linf={err_linf:.12e}")

    # Save matrices and tables.
    W_out = Path(OUT_DIR) / "city_directed_W_S000_no_selfloops.npy"
    np.save(W_out, W)
    print(f"[Saved] {W_out}")

    node_df = pd.DataFrame({
        "node_index": np.arange(N),
        "node_id": node_ids,
        "out_strength": out_strength,
        "in_strength": in_strength,
        "p0_free_walk": pi,
        "p_infty": p_inf,
        "phi0_weak_kappa": phi0,
        "phi1_weak_kappa": phi1,
        "phi_theory_at_kappa": phi_theory,
        "phi_infty_nonlinear": phi_inf,
        "abs_error_vs_theory": np.abs(phi_inf - phi_theory),
    })
    node_df["rank_phi_desc"] = node_df["phi_infty_nonlinear"].rank(method="first", ascending=False).astype(int)
    node_df = node_df.sort_values("rank_phi_desc")

    node_csv = Path(OUT_DIR) / "node_phi_distribution_directed_alpha_gamma_0p0003_kappa30000.csv"
    node_df.to_csv(node_csv, index=False)
    print(f"[Saved] {node_csv}")

    print("\nTop nodes by steady field phi_infty:")
    print(node_df[["rank_phi_desc", "node_id", "phi_infty_nonlinear", "p_infty", "in_strength", "out_strength"]].head(20).to_string(index=False))

    meta = {
        "network_definition": "directed W[i,j]=S000(origin i -> destination j), self-loops removed, no symmetrization",
        "W_source": load_stats["csv_path"],
        "N": int(N),
        "directed_edges": int(np.count_nonzero(W > 0)),
        "raw_positive_rows": int(load_stats["raw_positive_rows"]),
        "self_loop_positive_rows_dropped": int(load_stats["self_loop_positive_rows_dropped"]),
        "rho_W": float(rho_W),
        "alpha_over_beta_upper_bound": float(stable_bound),
        "beta": float(beta),
        "alpha_over_beta": float(ALPHA_OVER_BETA),
        "gamma_over_beta": float(GAMMA_OVER_BETA),
        "alpha": float(alpha),
        "gamma": float(gamma),
        "kappa": float(KAPPA_TARGET),
        "Lambda_kappa_gamma_over_beta": float(KAPPA_TARGET * GAMMA_OVER_BETA),
        "alpha_over_beta_times_rho_W": float(alpha_rho),
        "condition_number_betaI_minus_alphaW": float(cond_A),
        "fixed_point_tol": FIXED_POINT_TOL,
        "fixed_point_max_iter": FIXED_POINT_MAX_ITER,
        "fixed_point_damping": FIXED_POINT_DAMPING,
        "kappa_continuation": KAPPA_CONTINUATION,
        "continuation_history": continuation_history,
        "phi_min": float(phi_inf.min()),
        "phi_mean": float(phi_inf.mean()),
        "phi_max": float(phi_inf.max()),
        "phi_std": float(phi_inf.std()),
        "p_min": float(p_inf.min()),
        "p_max": float(p_inf.max()),
        "weak_kappa_error_l2": err_l2,
        "weak_kappa_error_linf": err_linf,
    }
    meta_json = Path(OUT_DIR) / "run_metadata_directed_alpha_gamma_0p0003_kappa30000.json"
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[Saved] {meta_json}")

    plot_field_network(W, node_ids, phi_inf, p_inf, OUT_DIR)
    plot_phi_rank(phi_inf, node_ids, OUT_DIR)

    print("\nDone.")


if __name__ == "__main__":
    main()
