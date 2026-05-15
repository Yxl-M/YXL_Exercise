#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scan the valid kappa range for the weak-kappa analytical solution
on the Tejon189 ant network.

Definition of the valid range:
    || phi_num(kappa) - phi_theory(kappa) ||_2 < 1e-6
where
    phi_theory(kappa) = phi0 + kappa * phi1
is the first-order weak-kappa analytical approximation.

Network file expected columns:
    source, target, weight
The code supports string node labels.

User-requested parameter setting:
    beta = 1
    alpha/beta, gamma/beta in [0.0005, 0.0010, 0.0015, 0.0020, 0.0025]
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
ANT_NETWORK_CSV = (
    "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.18Ants/"
    "tejon189_network_edges_for_simulation.csv"
)

OUT_DIR = (
    "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.18Ants/"
    "results_tejon189_kappa_range_scan"
)

BETA = 1.0
ALPHA_OVER_BETA_VALUES = np.array([0.0005, 0.0010, 0.0015, 0.0020, 0.0025], dtype=float)
GAMMA_OVER_BETA_VALUES = np.array([0.0005, 0.0010, 0.0015, 0.0020, 0.0025], dtype=float)

ERROR_THRESHOLD = 1e-6

# Kappa search settings
KAPPA_START = 1
KAPPA_EXPAND_FACTOR = 4.0
KAPPA_HARD_MAX = 800.0
KAPPA_BISECTION_ITERS = 50

# Fixed-point solver settings
FIXED_POINT_TOL = 1e-10
FIXED_POINT_MAX_ITER = 3000
FIXED_POINT_DAMPING = 0.7

# Numerical safeguard
COND_WARNING_THRESHOLD = 1e10


# ============================================================
# 1) Build weighted adjacency matrix W from CSV
# ============================================================
def load_ant_network_from_csv(csv_path: str):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot find CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"source", "target", "weight"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"CSV must contain columns {sorted(required)}, got {list(df.columns)}"
        )

    # keep only the columns needed for simulation
    df = df[["source", "target", "weight"]].copy()
    df["source"] = df["source"].astype(str)
    df["target"] = df["target"].astype(str)
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)
    df = df[df["weight"] > 0.0].copy()

    # map node labels -> indices
    node_labels = sorted(set(df["source"]).union(set(df["target"])))
    label_to_idx = {lab: i for i, lab in enumerate(node_labels)}
    idx_to_label = {i: lab for lab, i in label_to_idx.items()}

    N = len(node_labels)
    W = np.zeros((N, N), dtype=float)

    for _, row in df.iterrows():
        i = label_to_idx[row["source"]]
        j = label_to_idx[row["target"]]
        w = float(row["weight"])
        if i == j:
            continue
        W[i, j] += w
        W[j, i] += w

    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    M = int(np.count_nonzero(np.triu(W, 1)))
    return W, node_labels, label_to_idx, idx_to_label, M


# ============================================================
# 2) Transition matrix and stationary distribution
# ============================================================
def transition_matrix(W, phi, kappa):
    """P_ij(phi) = w_ij exp(kappa phi_j) / sum_l w_il exp(kappa phi_l)."""
    x = kappa * phi
    x = x - np.max(x)  # avoid overflow; normalized P is unchanged
    e = np.exp(x)
    num = W * e[None, :]
    denom = num.sum(axis=1)
    P = np.zeros_like(W)
    mask = denom > 0
    P[mask, :] = num[mask, :] / denom[mask, None]
    return P


def stationary_distribution_from_P(P):
    """Solve P.T p = p with sum(p)=1 using an augmented least-squares system."""
    N = P.shape[0]
    A = np.vstack([P.T - np.eye(N), np.ones((1, N))])
    b = np.zeros(N + 1)
    b[-1] = 1.0
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    p = np.real(p)
    p[p < 0] = 0.0
    s = p.sum()
    if s <= 0:
        p = np.ones(N) / N
    else:
        p /= s
    return p


# ============================================================
# 3) Weak-kappa theory objects
# ============================================================
def free_random_walk_objects(W):
    s = W.sum(axis=1)
    if np.any(s <= 0):
        bad = np.where(s <= 0)[0]
        raise ValueError(f"Isolated nodes with zero weighted degree: {bad[:20]}")
    P0 = W / s[:, None]
    pi = s / s.sum()  # valid because W is symmetric
    return P0, pi


def weak_kappa_theory(W, alpha, beta, gamma):
    """Return P0, pi, phi0, delta_p, phi1 so that phi_th = phi0 + kappa*phi1."""
    N = W.shape[0]
    P0, pi = free_random_walk_objects(W)

    A_field = beta * np.eye(N) - alpha * W
    phi0 = np.linalg.solve(A_field, gamma * pi)

    Phi0 = np.diag(phi0)
    bar_phi0 = P0 @ phi0
    barPhi0 = np.diag(bar_phi0)
    DeltaP0 = P0 @ Phi0 - barPhi0 @ P0

    L = np.eye(N) - P0.T
    b = DeltaP0.T @ pi

    # augmented system imposing sum(delta_p)=0
    A_aug = np.block([
        [L, pi.reshape(-1, 1)],
        [np.ones((1, N)), np.zeros((1, 1))]
    ])
    rhs_aug = np.concatenate([b, np.array([0.0])])

    sol = np.linalg.solve(A_aug, rhs_aug)
    delta_p = sol[:N]
    phi1 = np.linalg.solve(A_field, gamma * delta_p)
    return P0, pi, phi0, delta_p, phi1


# ============================================================
# 4) Full nonlinear steady state by fixed-point iteration
# ============================================================
def nonlinear_steady_state_fixed_point(W, alpha, beta, gamma, kappa,
                                       tol=1e-13, max_iter=20000, damping=0.7):
    """Solve p = stat(P(phi)), phi = (beta I - alpha W)^(-1) gamma p."""
    N = W.shape[0]
    _, pi = free_random_walk_objects(W)

    A_field = beta * np.eye(N) - alpha * W
    phi = np.linalg.solve(A_field, gamma * pi)
    p = pi.copy()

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


# ============================================================
# 5) Kappa validity test and search
# ============================================================
def phi_error_for_kappa(W, alpha, beta, gamma, kappa):
    _, _, phi0, _, phi1 = weak_kappa_theory(W, alpha, beta, gamma)
    _, phi_num, iters, fp_diff, converged = nonlinear_steady_state_fixed_point(
        W, alpha, beta, gamma, kappa,
        tol=FIXED_POINT_TOL,
        max_iter=FIXED_POINT_MAX_ITER,
        damping=FIXED_POINT_DAMPING,
    )
    phi_th = phi0 + kappa * phi1
    err = np.linalg.norm(phi_num - phi_th, 2)
    return err, iters, fp_diff, converged


def find_kappa_valid_range(W, alpha, beta, gamma,
                           threshold=1e-6,
                           kappa_start=1e-8,
                           expand_factor=2.0,
                           hard_max=100.0,
                           bisection_iters=50):
    """Find largest kappa such that ||phi_num - phi_th||_2 < threshold."""
    if gamma == 0.0:
        return {
            "kappa_max_valid": np.inf,
            "status": "trivial_unbounded_gamma_zero",
            "error_at_kappa_max": 0.0,
            "last_checked_invalid_kappa": np.nan,
            "error_at_invalid_kappa": np.nan,
            "num_error_evaluations": 0,
        }

    k_low = 0.0
    e_low = 0.0
    k = float(kappa_start)
    n_eval = 0
    last_valid_e = 0.0

    # expand until invalid or hard maximum
    while k <= hard_max:
        e, iters, fp_diff, conv = phi_error_for_kappa(W, alpha, beta, gamma, k)
        n_eval += 1
        if (not np.isfinite(e)) or (not conv):
            k_high = k
            e_high = e
            break
        if e < threshold:
            k_low = k
            e_low = e
            last_valid_e = e
            k *= expand_factor
        else:
            k_high = k
            e_high = e
            break
    else:
        return {
            "kappa_max_valid": hard_max,
            "status": "valid_at_hard_max",
            "error_at_kappa_max": last_valid_e,
            "last_checked_invalid_kappa": np.nan,
            "error_at_invalid_kappa": np.nan,
            "num_error_evaluations": n_eval,
        }

    if k_low == 0.0:
        return {
            "kappa_max_valid": 0.0,
            "status": "invalid_at_kappa_start",
            "error_at_kappa_max": 0.0,
            "last_checked_invalid_kappa": k_high,
            "error_at_invalid_kappa": e_high,
            "num_error_evaluations": n_eval,
        }

    best_k = k_low
    best_e = e_low
    for _ in range(bisection_iters):
        km = 0.5 * (k_low + k_high)
        e, iters, fp_diff, conv = phi_error_for_kappa(W, alpha, beta, gamma, km)
        n_eval += 1
        if np.isfinite(e) and conv and e < threshold:
            k_low = km
            best_k = km
            best_e = e
        else:
            k_high = km
            e_high = e
    KAPPA_START
    return {
        "kappa_max_valid": best_k,
        "status": "bounded",
        "error_at_kappa_max": best_e,
        "last_checked_invalid_kappa": k_high,
        "error_at_invalid_kappa": e_high,
        "num_error_evaluations": n_eval,
    }


# ============================================================
# 6) Main scan
# ============================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    W, node_labels, label_to_idx, idx_to_label, M = load_ant_network_from_csv(ANT_NETWORK_CSV)
    N = W.shape[0]
    rho_W = float(np.linalg.eigvalsh(W).max())
    alpha_over_beta_upper = 1.0 / rho_W
    weighted_degree = W.sum(axis=1)

    print("\n========== Tejon189 kappa valid-range scan ==========")
    print("Network CSV:", ANT_NETWORK_CSV)
    print("Out dir    :", OUT_DIR)
    print(f"N={N}, M={M}")
    print(f"rho(W) = {rho_W:.15g}")
    print(f"Spectral stability condition: alpha/beta < 1/rho(W) = {alpha_over_beta_upper:.15g}")
    print(f"mean weighted degree = {weighted_degree.mean():.15g}")
    print(f"std weighted degree  = {weighted_degree.std():.15g}")
    print(f"beta fixed at {BETA}")
    print("alpha/beta values:", ALPHA_OVER_BETA_VALUES)
    print("gamma/beta values:", GAMMA_OVER_BETA_VALUES)
    print(f"error threshold = {ERROR_THRESHOLD:g}")
    print(f"kappa hard max = {KAPPA_HARD_MAX:g}")

    rows = []
    for a_over_b in ALPHA_OVER_BETA_VALUES:
        for g_over_b in GAMMA_OVER_BETA_VALUES:
            alpha = a_over_b * BETA
            beta = BETA
            gamma = g_over_b * BETA
            stable_margin = 1.0 - a_over_b * rho_W
            is_stable = stable_margin > 0.0

            row = {
                "alpha_over_beta": a_over_b,
                "gamma_over_beta": g_over_b,
                "beta": beta,
                "alpha": alpha,
                "gamma": gamma,
                "rho_W": rho_W,
                "alpha_over_beta_times_rho_W": a_over_b * rho_W,
                "stable_margin_1_minus_alpha_beta_rhoW": stable_margin,
                "spectrally_stable": bool(is_stable),
            }

            print("\n--------------------------------------------------")
            print(f"alpha/beta={a_over_b:.4g}, gamma/beta={g_over_b:.4g}, "
                  f"(alpha/beta)*rho(W)={a_over_b * rho_W:.9g}")

            if not is_stable:
                print("  [SKIP] outside spectral stability region.")
                row.update({
                    "kappa_max_valid": np.nan,
                    "status": "unstable_alpha_beta",
                    "error_at_kappa_max": np.nan,
                    "last_checked_invalid_kappa": np.nan,
                    "error_at_invalid_kappa": np.nan,
                    "num_error_evaluations": 0,
                    "condition_number_betaI_minus_alphaW": np.inf,
                    "Lambda_max_valid": np.nan,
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
            row["Lambda_max_valid"] = (
                row["kappa_max_valid"] * g_over_b
                if np.isfinite(row["kappa_max_valid"])
                else np.inf
            )

            print(f"  status = {row['status']}")
            print(f"  kappa_max_valid = {row['kappa_max_valid']:.15g}" if np.isfinite(row['kappa_max_valid']) else "  kappa_max_valid = inf")
            print(f"  Lambda_max_valid = {row['Lambda_max_valid']:.15g}" if np.isfinite(row['Lambda_max_valid']) else "  Lambda_max_valid = inf")
            print(f"  error_at_kappa_max = {row['error_at_kappa_max']:.6e}")
            rows.append(row)

    df = pd.DataFrame(rows)
    csv_out = os.path.join(OUT_DIR, "tejon189_kappa_valid_range_by_alpha_beta_gamma_beta.csv")
    df.to_csv(csv_out, index=False)
    print("\n[Saved]", csv_out)

    metadata = {
        "network_csv": ANT_NETWORK_CSV,
        "N": int(N),
        "M": int(M),
        "rho_W": rho_W,
        "alpha_over_beta_upper_bound": alpha_over_beta_upper,
        "beta_fixed": BETA,
        "alpha_over_beta_values": ALPHA_OVER_BETA_VALUES.tolist(),
        "gamma_over_beta_values": GAMMA_OVER_BETA_VALUES.tolist(),
        "error_threshold": ERROR_THRESHOLD,
        "kappa_start": KAPPA_START,
        "kappa_expand_factor": KAPPA_EXPAND_FACTOR,
        "kappa_hard_max": KAPPA_HARD_MAX,
        "kappa_bisection_iters": KAPPA_BISECTION_ITERS,
        "fixed_point_tol": FIXED_POINT_TOL,
        "fixed_point_max_iter": FIXED_POINT_MAX_ITER,
        "fixed_point_damping": FIXED_POINT_DAMPING,
    }
    json_out = os.path.join(OUT_DIR, "tejon189_kappa_scan_metadata.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print("[Saved]", json_out)

    # Heatmap of kappa_max_valid
    pivot = df.pivot(index="gamma_over_beta", columns="alpha_over_beta", values="kappa_max_valid")
    plt.figure(figsize=(7.5, 6))
    Z = pivot.values.astype(float)
    Z_plot = np.where(np.isinf(Z), KAPPA_HARD_MAX, Z)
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
    plt.title(r"Tejon189: max valid $\kappa$ with $\|\phi_{num}-\phi_{th}\|_2<10^{-6}$")
    plt.tight_layout()
    fig_out = os.path.join(OUT_DIR, "tejon189_kappa_max_valid_heatmap.pdf")
    plt.savefig(fig_out, bbox_inches="tight")
    print("[Saved]", fig_out)

    print("\n========== Compact result ==========")
    show_cols = [
        "alpha_over_beta", "gamma_over_beta",
        "alpha_over_beta_times_rho_W",
        "kappa_max_valid", "Lambda_max_valid",
        "status", "error_at_kappa_max"
    ]
    print(df[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
