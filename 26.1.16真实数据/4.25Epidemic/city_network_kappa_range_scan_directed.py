#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Directed Austin commuting-network kappa valid-range scan.

Network definition used in this script:
  - CSV edge table: city_network_edges.csv
  - directed edge: origin -> destination
  - edge weight: S000
  - self-loop origin == destination is NOT treated as an edge
  - no symmetrization: W_ij = S000(i -> j)

Goal:
  1) Build the directed weighted adjacency matrix W from the commuting edge table.
  2) Compute the spectral radius rho(W) and the admissible alpha/beta bound:
         (alpha/beta) * rho(W) < 1.
  3) Fix beta = 1 and scan alpha/beta and gamma/beta values.
  4) For each stable pair, find the largest kappa such that
         || phi_num(kappa) - phi_theory(kappa) ||_2 < 1e-6.

Model:
  Field steady state:
      phi = (beta I - alpha W)^(-1) gamma p

  Adaptive walker transition matrix:
      P_ij(phi) = W_ij exp(kappa phi_j) / sum_l W_il exp(kappa phi_l)

  Full nonlinear steady state:
      p = stationary distribution of P(phi)
      phi = (beta I - alpha W)^(-1) gamma p

  Weak-kappa analytical solution:
      phi_th(kappa) = phi0 + kappa phi1

Important directed-network correction:
  For a directed W, the free-walk stationary distribution pi is NOT the
  weighted-degree distribution. It is solved from
      P0.T @ pi = pi, sum(pi)=1,
  where P0 is the row-normalized directed transition matrix.
"""

import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# User settings
# ============================================================

# Put this script in the same directory as city_network_edges.csv, or use an absolute path.
CITY_EDGE_CSV = (
    "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.25Epidemic/"
    "Austin_extracted/Austin/city_network_edges.csv"
)

OUT_DIR = (
    "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.25Epidemic/"
    "results_city_kappa_range_scan_directed"
)

# beta is fixed. Because we scan alpha/beta and gamma/beta, beta=1 is natural.
BETA = 1.0

# Requested parameter grid for the Austin directed commuting network.
ALPHA_OVER_BETA_VALUES = np.array([1e-4, 2e-4, 3e-4, 4e-4], dtype=float)
GAMMA_OVER_BETA_VALUES = np.array([1e-4, 2e-4, 3e-4, 4e-4], dtype=float)

ERROR_THRESHOLD = 1e-6

# Kappa search settings.
# If a pair remains valid at KAPPA_HARD_MAX, the true valid range is >= KAPPA_HARD_MAX.
KAPPA_START = 100
KAPPA_EXPAND_FACTOR = 8.0
KAPPA_HARD_MAX = 50000.0
KAPPA_BISECTION_ITERS = 20

# Fixed-point solver settings.
FIXED_POINT_TOL = 1e-10
FIXED_POINT_MAX_ITER = 2000
FIXED_POINT_DAMPING = 0.7

# Numerical safeguards.
COND_WARNING_THRESHOLD = 1e10


# ============================================================
# Network construction
# ============================================================

def _resolve_path(path_string: str) -> Path:
    """Use the absolute path if it exists; otherwise try the current working directory."""
    p = Path(path_string)
    if p.exists():
        return p
    local = Path.cwd() / Path(path_string).name
    if local.exists():
        return local
    raise FileNotFoundError(
        "Cannot find edge CSV. Tried:\n"
        f"  1) {p}\n"
        f"  2) {local}\n"
    )


def load_directed_commuting_matrix(edge_csv: str):
    """
    Build directed W from edge table.

    Required columns:
      origin, destination, S000

    Definition:
      W[i, j] += S000 for origin_i -> destination_j
      origin == destination rows are dropped
      negative or nonfinite S000 values are dropped
      diagonal is set to zero again as a safety check
    """
    csv_path = _resolve_path(edge_csv)
    df = pd.read_csv(csv_path)

    required = {"origin", "destination", "S000"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns {missing}. Available columns: {list(df.columns)}")

    df = df[["origin", "destination", "S000"]].copy()
    df["S000"] = pd.to_numeric(df["S000"], errors="coerce")
    df = df[np.isfinite(df["S000"].values)]
    df = df[df["S000"] > 0.0]

    n_rows_raw_positive = len(df)
    df = df[df["origin"] != df["destination"]].copy()
    n_rows_after_self_loop_drop = len(df)
    n_self_loop_rows_dropped = n_rows_raw_positive - n_rows_after_self_loop_drop

    # Use all nodes that appear as either origin or destination after self-loop removal.
    node_ids = pd.Index(pd.concat([df["origin"], df["destination"]], axis=0).unique())
    node_ids = node_ids.sort_values()
    node_to_idx = {node: i for i, node in enumerate(node_ids)}
    N = len(node_ids)

    W = np.zeros((N, N), dtype=float)
    grouped = df.groupby(["origin", "destination"], as_index=False)["S000"].sum()
    for row in grouped.itertuples(index=False):
        i = node_to_idx[row.origin]
        j = node_to_idx[row.destination]
        if i != j:
            W[i, j] += float(row.S000)

    np.fill_diagonal(W, 0.0)
    W[~np.isfinite(W)] = 0.0
    W[W < 0.0] = 0.0

    out_strength = W.sum(axis=1)
    in_strength = W.sum(axis=0)

    if np.any(out_strength <= 0):
        bad = np.where(out_strength <= 0)[0]
        raise ValueError(
            "Directed network contains nodes with zero out-strength, so P0 row-normalization fails.\n"
            f"First bad node indices: {bad[:20].tolist()}\n"
            f"First bad node IDs: {[str(node_ids[i]) for i in bad[:20]]}"
        )

    meta = {
        "source": str(csv_path),
        "N": int(N),
        "raw_positive_rows": int(n_rows_raw_positive),
        "rows_after_self_loop_drop": int(n_rows_after_self_loop_drop),
        "self_loop_rows_dropped": int(n_self_loop_rows_dropped),
        "directed_edges_after_grouping": int(np.count_nonzero(W)),
        "total_directed_weight": float(W.sum()),
        "out_strength_min": float(out_strength.min()),
        "out_strength_mean": float(out_strength.mean()),
        "out_strength_max": float(out_strength.max()),
        "in_strength_min": float(in_strength.min()),
        "in_strength_mean": float(in_strength.mean()),
        "in_strength_max": float(in_strength.max()),
    }
    return W, node_ids.to_numpy(), meta


# ============================================================
# Linear algebra and Markov-chain helpers
# ============================================================

def spectral_radius_general_matrix(W: np.ndarray) -> float:
    """Spectral radius rho(W)=max_i |lambda_i(W)| for a possibly directed matrix."""
    eigvals = np.linalg.eigvals(W)
    return float(np.max(np.abs(eigvals)))


def transition_matrix(W: np.ndarray, phi: np.ndarray, kappa: float) -> np.ndarray:
    """P_ij(phi)=W_ij exp(kappa phi_j) / sum_l W_il exp(kappa phi_l)."""
    x = kappa * phi
    x = x - np.max(x)  # global shift prevents overflow; row-normalized P is unchanged
    e = np.exp(x)
    num = W * e[None, :]
    denom = num.sum(axis=1)

    if np.any(denom <= 0.0):
        bad = np.where(denom <= 0.0)[0]
        raise ValueError(f"Rows with zero transition denominator: {bad[:20].tolist()}")

    return num / denom[:, None]


def stationary_distribution_from_P(P: np.ndarray) -> np.ndarray:
    """
    Solve P.T @ p = p, sum(p)=1 using an augmented least-squares system.

    This is robust for small/medium networks and avoids assuming reversibility.
    """
    N = P.shape[0]
    A = np.vstack([P.T - np.eye(N), np.ones((1, N))])
    b = np.zeros(N + 1)
    b[-1] = 1.0
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    p = np.real(p)
    p[p < 0.0] = 0.0
    s = p.sum()
    if s <= 0.0:
        p = np.ones(N, dtype=float) / N
    else:
        p /= s
    return p


def free_random_walk_objects_directed(W: np.ndarray):
    """
    Directed free random walk:
      P0_ij = W_ij / sum_l W_il
      pi solves P0.T @ pi = pi, sum(pi)=1
    """
    out_strength = W.sum(axis=1)
    if np.any(out_strength <= 0.0):
        bad = np.where(out_strength <= 0.0)[0]
        raise ValueError(f"Zero out-strength nodes: {bad[:20].tolist()}")
    P0 = W / out_strength[:, None]
    pi = stationary_distribution_from_P(P0)
    return P0, pi


# ============================================================
# Weak-kappa theory and nonlinear solver
# ============================================================

def weak_kappa_theory_directed(W: np.ndarray, alpha: float, beta: float, gamma: float):
    """
    Return P0, pi, phi0, delta_p, phi1 for the directed network.

    Weak-kappa expansion:
      P(kappa) = P0 + kappa DeltaP0 + O(kappa^2)
      p(kappa) = pi + kappa delta_p + O(kappa^2)
      phi(kappa) = phi0 + kappa phi1 + O(kappa^2)

    where
      phi0 = (beta I - alpha W)^(-1) gamma pi
      (I - P0.T) delta_p = DeltaP0.T pi, sum(delta_p)=0
      phi1 = (beta I - alpha W)^(-1) gamma delta_p
    """
    N = W.shape[0]
    P0, pi = free_random_walk_objects_directed(W)

    A_field = beta * np.eye(N) - alpha * W
    phi0 = np.linalg.solve(A_field, gamma * pi)

    # DeltaP0_ij = P0_ij * (phi0_j - sum_l P0_il phi0_l)
    row_mean_phi0 = P0 @ phi0
    DeltaP0 = P0 * (phi0[None, :] - row_mean_phi0[:, None])

    L = np.eye(N) - P0.T
    b = DeltaP0.T @ pi

    # Augmented system imposes sum(delta_p)=0.
    A_aug = np.block([
        [L, np.ones((N, 1))],
        [np.ones((1, N)), np.zeros((1, 1))]
    ])
    rhs_aug = np.concatenate([b, np.array([0.0])])
    sol = np.linalg.solve(A_aug, rhs_aug)
    delta_p = sol[:N]

    phi1 = np.linalg.solve(A_field, gamma * delta_p)
    return P0, pi, phi0, delta_p, phi1


def nonlinear_steady_state_fixed_point_directed(
    W: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    kappa: float,
    tol: float = 1e-13,
    max_iter: int = 10000,
    damping: float = 0.7,
):
    """Solve p=stat(P(phi)), phi=(beta I-alpha W)^(-1) gamma p by fixed-point iteration."""
    N = W.shape[0]
    _, pi = free_random_walk_objects_directed(W)
    A_field = beta * np.eye(N) - alpha * W

    p = pi.copy()
    phi = np.linalg.solve(A_field, gamma * p)

    diff = np.inf
    for it in range(1, max_iter + 1):
        P = transition_matrix(W, phi, kappa)
        p_new = stationary_distribution_from_P(P)
        phi_new = np.linalg.solve(A_field, gamma * p_new)

        phi_next = (1.0 - damping) * phi + damping * phi_new
        p_next = (1.0 - damping) * p + damping * p_new
        p_next = np.maximum(p_next, 0.0)
        p_next /= p_next.sum()

        diff = max(np.linalg.norm(phi_next - phi, 2), np.linalg.norm(p_next - p, 1))
        phi, p = phi_next, p_next

        if diff < tol:
            return p, phi, it, diff, True

    return p, phi, max_iter, diff, False


def phi_error_for_kappa(W: np.ndarray, alpha: float, beta: float, gamma: float, kappa: float):
    _, _, phi0, _, phi1 = weak_kappa_theory_directed(W, alpha, beta, gamma)
    _, phi_num, iters, fp_diff, converged = nonlinear_steady_state_fixed_point_directed(
        W, alpha, beta, gamma, kappa,
        tol=FIXED_POINT_TOL,
        max_iter=FIXED_POINT_MAX_ITER,
        damping=FIXED_POINT_DAMPING,
    )
    phi_th = phi0 + kappa * phi1
    err_l2 = float(np.linalg.norm(phi_num - phi_th, 2))
    err_linf = float(np.linalg.norm(phi_num - phi_th, np.inf))
    return err_l2, err_linf, iters, fp_diff, converged


def find_kappa_valid_range(
    W: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    threshold: float = 1e-6,
    kappa_start: float = 1e-8,
    expand_factor: float = 2.0,
    hard_max: float = 400.0,
    bisection_iters: int = 50,
):
    """Find largest kappa such that L2 error(kappa) < threshold."""
    if gamma == 0.0:
        return {
            "kappa_max_valid": np.inf,
            "status": "trivial_unbounded_gamma_zero",
            "error_l2_at_kappa_max": 0.0,
            "error_linf_at_kappa_max": 0.0,
            "last_checked_invalid_kappa": np.nan,
            "error_l2_at_invalid_kappa": np.nan,
            "error_linf_at_invalid_kappa": np.nan,
            "num_error_evaluations": 0,
        }

    k_low = 0.0
    e_low = 0.0
    einf_low = 0.0
    k = float(kappa_start)
    n_eval = 0

    # Expand until invalid or hard maximum.
    while k <= hard_max:
        e, einf, iters, fp_diff, conv = phi_error_for_kappa(W, alpha, beta, gamma, k)
        n_eval += 1

        if (not np.isfinite(e)) or (not conv):
            k_high = k
            e_high = e
            einf_high = einf
            break

        if e < threshold:
            k_low = k
            e_low = e
            einf_low = einf
            k *= expand_factor
        else:
            k_high = k
            e_high = e
            einf_high = einf
            break
    else:
        return {
            "kappa_max_valid": hard_max,
            "status": "valid_at_hard_max",
            "error_l2_at_kappa_max": e_low,
            "error_linf_at_kappa_max": einf_low,
            "last_checked_invalid_kappa": np.nan,
            "error_l2_at_invalid_kappa": np.nan,
            "error_linf_at_invalid_kappa": np.nan,
            "num_error_evaluations": n_eval,
        }

    if k_low == 0.0:
        return {
            "kappa_max_valid": 0.0,
            "status": "invalid_at_kappa_start",
            "error_l2_at_kappa_max": 0.0,
            "error_linf_at_kappa_max": 0.0,
            "last_checked_invalid_kappa": k_high,
            "error_l2_at_invalid_kappa": e_high,
            "error_linf_at_invalid_kappa": einf_high,
            "num_error_evaluations": n_eval,
        }

    best_k = k_low
    best_e = e_low
    best_einf = einf_low

    for _ in range(bisection_iters):
        km = 0.5 * (k_low + k_high)
        e, einf, iters, fp_diff, conv = phi_error_for_kappa(W, alpha, beta, gamma, km)
        n_eval += 1

        if np.isfinite(e) and conv and e < threshold:
            k_low = km
            best_k = km
            best_e = e
            best_einf = einf
        else:
            k_high = km
            e_high = e
            einf_high = einf

    return {
        "kappa_max_valid": best_k,
        "status": "bounded",
        "error_l2_at_kappa_max": best_e,
        "error_linf_at_kappa_max": best_einf,
        "last_checked_invalid_kappa": k_high,
        "error_l2_at_invalid_kappa": e_high,
        "error_linf_at_invalid_kappa": einf_high,
        "num_error_evaluations": n_eval,
    }


# ============================================================
# Main scan
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    W, node_ids, net_meta = load_directed_commuting_matrix(CITY_EDGE_CSV)
    N = W.shape[0]
    rho_W = spectral_radius_general_matrix(W)
    alpha_over_beta_upper = 1.0 / rho_W

    # Save the exact matrix and node ordering used in the scan.
    np.save(os.path.join(OUT_DIR, "city_directed_W_S000_no_selfloops.npy"), W)
    pd.DataFrame({"index": np.arange(N), "node_id": node_ids}).to_csv(
        os.path.join(OUT_DIR, "city_directed_node_ids.csv"), index=False
    )

    print("\n========== Directed Austin/community kappa valid-range scan ==========")
    print("W source:", net_meta["source"])
    print("out_dir :", OUT_DIR)
    print(f"N={N}, directed_edges={net_meta['directed_edges_after_grouping']}")
    print(f"raw positive rows={net_meta['raw_positive_rows']}, "
          f"self-loop rows dropped={net_meta['self_loop_rows_dropped']}")
    print("out-strength: "
          f"min={net_meta['out_strength_min']:.6g}, "
          f"mean={net_meta['out_strength_mean']:.6g}, "
          f"max={net_meta['out_strength_max']:.6g}")
    print("in-strength : "
          f"min={net_meta['in_strength_min']:.6g}, "
          f"mean={net_meta['in_strength_mean']:.6g}, "
          f"max={net_meta['in_strength_max']:.6g}")
    print(f"rho(W) = {rho_W:.12g}")
    print(f"Spectral stability condition: alpha/beta < 1/rho(W) = {alpha_over_beta_upper:.12g}")
    print(f"beta fixed at {BETA}")
    print("alpha/beta values:", ALPHA_OVER_BETA_VALUES)
    print("gamma/beta values:", GAMMA_OVER_BETA_VALUES)
    print(f"error threshold = {ERROR_THRESHOLD:g}")
    print(f"kappa hard max = {KAPPA_HARD_MAX:g}")

    rows = []
    for a_over_b in ALPHA_OVER_BETA_VALUES:
        for g_over_b in GAMMA_OVER_BETA_VALUES:
            stable_margin = 1.0 - a_over_b * rho_W
            is_stable = stable_margin > 0.0
            alpha = a_over_b * BETA
            beta = BETA
            gamma = g_over_b * BETA

            row = {
                "network_type": "directed_S000_no_selfloops",
                "alpha_over_beta": float(a_over_b),
                "gamma_over_beta": float(g_over_b),
                "beta": float(beta),
                "alpha": float(alpha),
                "gamma": float(gamma),
                "rho_W": float(rho_W),
                "alpha_over_beta_times_rho_W": float(a_over_b * rho_W),
                "stable_margin_1_minus_alpha_beta_rhoW": float(stable_margin),
                "spectrally_stable": bool(is_stable),
            }

            print("\n--------------------------------------------------")
            print(f"alpha/beta={a_over_b:g}, gamma/beta={g_over_b:g}, "
                  f"(alpha/beta)*rho(W)={a_over_b * rho_W:.6g}")

            if not is_stable:
                print("  [SKIP] outside spectral stability region.")
                row.update({
                    "kappa_max_valid": np.nan,
                    "status": "unstable_alpha_beta",
                    "error_l2_at_kappa_max": np.nan,
                    "error_linf_at_kappa_max": np.nan,
                    "last_checked_invalid_kappa": np.nan,
                    "error_l2_at_invalid_kappa": np.nan,
                    "error_linf_at_invalid_kappa": np.nan,
                    "num_error_evaluations": 0,
                    "condition_number_betaI_minus_alphaW": np.inf,
                    "Lambda_max_valid_kappa_gamma_over_beta": np.nan,
                })
                rows.append(row)
                continue

            A_field = beta * np.eye(N) - alpha * W
            cond_A = float(np.linalg.cond(A_field))
            row["condition_number_betaI_minus_alphaW"] = cond_A
            if cond_A > COND_WARNING_THRESHOLD:
                print(f"  [WARN] condition number is large: {cond_A:.3e}")

            result = find_kappa_valid_range(
                W, alpha, beta, gamma,
                threshold=ERROR_THRESHOLD,
                kappa_start=KAPPA_START,
                expand_factor=KAPPA_EXPAND_FACTOR,
                hard_max=KAPPA_HARD_MAX,
                bisection_iters=KAPPA_BISECTION_ITERS,
            )
            row.update(result)
            if np.isfinite(row["kappa_max_valid"]):
                row["Lambda_max_valid_kappa_gamma_over_beta"] = row["kappa_max_valid"] * g_over_b
            else:
                row["Lambda_max_valid_kappa_gamma_over_beta"] = np.inf

            print(f"  status = {row['status']}")
            print(f"  kappa_max_valid = {row['kappa_max_valid']}")
            print(f"  Lambda_max_valid = {row['Lambda_max_valid_kappa_gamma_over_beta']}")
            print(f"  error_l2_at_kappa_max = {row['error_l2_at_kappa_max']}")
            print(f"  error_linf_at_kappa_max = {row['error_linf_at_kappa_max']}")
            rows.append(row)

    df = pd.DataFrame(rows)

    csv_out = os.path.join(OUT_DIR, "kappa_valid_range_by_alpha_beta_gamma_beta_directed.csv")
    df.to_csv(csv_out, index=False)
    print("\n[Saved]", csv_out)

    metadata = {
        "network_definition": "directed W_ij=S000(origin_i -> destination_j), origin==destination dropped, no symmetrization",
        "network_metadata": net_meta,
        "N": int(N),
        "rho_W": float(rho_W),
        "alpha_over_beta_upper_bound": float(alpha_over_beta_upper),
        "beta_fixed": float(BETA),
        "alpha_over_beta_values": ALPHA_OVER_BETA_VALUES.tolist(),
        "gamma_over_beta_values": GAMMA_OVER_BETA_VALUES.tolist(),
        "error_threshold_l2": float(ERROR_THRESHOLD),
        "kappa_start": float(KAPPA_START),
        "kappa_expand_factor": float(KAPPA_EXPAND_FACTOR),
        "kappa_hard_max": float(KAPPA_HARD_MAX),
        "kappa_bisection_iters": int(KAPPA_BISECTION_ITERS),
        "fixed_point_tol": float(FIXED_POINT_TOL),
        "fixed_point_max_iter": int(FIXED_POINT_MAX_ITER),
        "fixed_point_damping": float(FIXED_POINT_DAMPING),
    }
    json_out = os.path.join(OUT_DIR, "kappa_scan_metadata_directed.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print("[Saved]", json_out)

    # Heatmap for kappa_max_valid.
    pivot = df.pivot(index="gamma_over_beta", columns="alpha_over_beta", values="kappa_max_valid")
    Z = pivot.values.astype(float)
    Z_plot = np.where(np.isinf(Z), KAPPA_HARD_MAX, Z)

    plt.figure(figsize=(8, 6))
    im = plt.imshow(
        Z_plot,
        origin="lower",
        aspect="auto",
        extent=[
            ALPHA_OVER_BETA_VALUES.min(),
            ALPHA_OVER_BETA_VALUES.max(),
            GAMMA_OVER_BETA_VALUES.min(),
            GAMMA_OVER_BETA_VALUES.max(),
        ],
    )
    plt.colorbar(im, label=r"$\kappa_{\max}$ valid")
    plt.xlabel(r"$\alpha/\beta$")
    plt.ylabel(r"$\gamma/\beta$")
    plt.title(r"Directed Austin network: max valid $\kappa$, $\|\phi_{num}-\phi_{th}\|_2<10^{-6}$")
    plt.tight_layout()
    fig_out = os.path.join(OUT_DIR, "kappa_max_valid_heatmap_directed.pdf")
    plt.savefig(fig_out, bbox_inches="tight")
    print("[Saved]", fig_out)

    print("\n========== Compact result ==========")
    show_cols = [
        "alpha_over_beta", "gamma_over_beta",
        "alpha_over_beta_times_rho_W", "spectrally_stable",
        "kappa_max_valid", "Lambda_max_valid_kappa_gamma_over_beta",
        "status", "error_l2_at_kappa_max", "error_linf_at_kappa_max",
    ]
    print(df[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
