#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scan the effective kappa range for the weak-kappa analytical solution
on the brain SC connectome.

Goal:
  1) Compute the admissible alpha/beta range from the spectral condition
        (alpha/beta) * rho(W) < 1.
  2) Fix beta as a constant, choose discrete values of alpha/beta and gamma/beta,
     e.g. [0, 2, 4, 6] x [0, 2, 4, 6].
  3) For each pair, find the largest kappa such that
        || phi_num(kappa) - phi_theory(kappa) ||_2 < 1e-6.

The full nonlinear steady state is solved by fixed-point iteration:
    p = stationary distribution of P(phi)
    phi = (beta I - alpha W)^(-1) gamma p

The analytical weak-kappa solution is:
    phi_th = phi0 + kappa * phi1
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

BRAIN_CONNECTOME_CSV = (
    "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.26Brain/"
    "sub-1_ses-1_Probabilistic-Tractography_36-Lausanne-Dilated_CountScaled.csv"
)

# Optional fallback if you want to run this script from a directory containing W_CountScaled.npy
W_NPY_FALLBACK = "W_CountScaled.npy"

OUT_DIR = (
    "/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.26Brain/"
    "results_brain_sub1_kappa_range_scan"
)

# beta is fixed. Because we scan alpha/beta and gamma/beta, beta=1 is the cleanest choice.
BETA = 1.0

# Discrete parameter values requested by the user.
ALPHA_OVER_BETA_VALUES = np.array([0.1, 2.1, 4.1, 6.1], dtype=float)
GAMMA_OVER_BETA_VALUES = np.array([0.1, 2.1, 4.1, 6.1], dtype=float)

ERROR_THRESHOLD = 1e-6

# Kappa search settings.
# The algorithm first expands kappa until the error becomes invalid, then bisects.
KAPPA_START = 1e-8
KAPPA_EXPAND_FACTOR = 2.0
KAPPA_HARD_MAX = 10.0
KAPPA_BISECTION_ITERS = 50

# Fixed-point solver settings.
FIXED_POINT_TOL = 1e-13
FIXED_POINT_MAX_ITER = 10000
FIXED_POINT_DAMPING = 0.7

# Numerical safeguards.
COND_WARNING_THRESHOLD = 1e10


def load_weight_matrix(csv_path: str, npy_fallback: str = "W_CountScaled.npy"):
    csv_path = Path(csv_path)
    if csv_path.exists():
        W = pd.read_csv(csv_path, header=None).values.astype(float)
        source = str(csv_path)
    elif Path(npy_fallback).exists():
        W = np.load(npy_fallback).astype(float)
        source = str(Path(npy_fallback).resolve())
    else:
        raise FileNotFoundError(
            "Cannot find connectome CSV or fallback NPY.\n"
            f"CSV path: {csv_path}\n"
            f"NPY fallback: {Path(npy_fallback).resolve()}"
        )

    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"W must be a square matrix, got shape={W.shape}")

    W = np.asarray(W, dtype=float)
    W[~np.isfinite(W)] = 0.0
    W[W < 0.0] = 0.0
    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    return W, source


def transition_matrix(W, phi, kappa):
    """P_ij(phi) = w_ij exp(kappa phi_j) / sum_l w_il exp(kappa phi_l)."""
    x = kappa * phi
    x = x - np.max(x)  # prevent overflow; row-normalized P is unchanged
    e = np.exp(x)
    num = W * e[None, :]
    denom = num.sum(axis=1)
    P = np.zeros_like(W)
    mask = denom > 0
    P[mask, :] = num[mask, :] / denom[mask, None]
    return P


def stationary_distribution_from_P(P):
    """Solve P.T @ p = p, sum(p)=1 via an augmented least-squares system."""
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


def free_random_walk_objects(W):
    s = W.sum(axis=1)
    if np.any(s <= 0):
        bad = np.where(s <= 0)[0]
        raise ValueError(f"Isolated nodes with zero weighted degree: {bad[:20]}")
    P0 = W / s[:, None]
    pi = s / s.sum()  # for symmetric W
    return P0, pi


def weak_kappa_theory(W, alpha, beta, gamma):
    """Return P0, pi, phi0, delta_p, phi1; phi_th(kappa)=phi0+kappa*phi1."""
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

    # Augmented system imposes sum(delta_p)=0.
    A_aug = np.block([
        [L, pi.reshape(-1, 1)],
        [np.ones((1, N)), np.zeros((1, 1))]
    ])
    rhs_aug = np.concatenate([b, np.array([0.0])])
    sol = np.linalg.solve(A_aug, rhs_aug)
    delta_p = sol[:N]
    phi1 = np.linalg.solve(A_field, gamma * delta_p)
    return P0, pi, phi0, delta_p, phi1


def nonlinear_steady_state_fixed_point(W, alpha, beta, gamma, kappa,
                                       tol=1e-13, max_iter=10000, damping=0.7):
    """Solve p=stat(P(phi)), phi=(beta I-alpha W)^(-1) gamma p."""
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
                           hard_max=10.0,
                           bisection_iters=50):
    """Find largest kappa such that error(kappa) < threshold."""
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

    # Expand until invalid or hard maximum.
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

    return {
        "kappa_max_valid": best_k,
        "status": "bounded",
        "error_at_kappa_max": best_e,
        "last_checked_invalid_kappa": k_high,
        "error_at_invalid_kappa": e_high,
        "num_error_evaluations": n_eval,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    W, source = load_weight_matrix(BRAIN_CONNECTOME_CSV, W_NPY_FALLBACK)
    N = W.shape[0]
    rho_W = float(np.linalg.eigvalsh(W).max())
    alpha_over_beta_upper = 1.0 / rho_W

    print("\n========== Kappa valid-range scan ==========")
    print("W source:", source)
    print("out_dir :", OUT_DIR)
    print(f"N={N}")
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
            print(f"alpha/beta={a_over_b:g}, gamma/beta={g_over_b:g}, "
                  f"(alpha/beta)*rho(W)={a_over_b * rho_W:.6g}")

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
            row["Lambda_max_valid"] = row["kappa_max_valid"] * g_over_b if np.isfinite(row["kappa_max_valid"]) else np.inf

            print(f"  status = {row['status']}")
            print(f"  kappa_max_valid = {row['kappa_max_valid']}")
            print(f"  Lambda_max_valid = {row['Lambda_max_valid']}")
            print(f"  error_at_kappa_max = {row['error_at_kappa_max']}")
            rows.append(row)

    df = pd.DataFrame(rows)
    csv_out = os.path.join(OUT_DIR, "kappa_valid_range_by_alpha_beta_gamma_beta.csv")
    df.to_csv(csv_out, index=False)
    print("\n[Saved]", csv_out)

    metadata = {
        "W_source": source,
        "N": int(N),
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
    json_out = os.path.join(OUT_DIR, "kappa_scan_metadata.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print("[Saved]", json_out)

    # Heatmap for kappa_max_valid.
    pivot = df.pivot(index="gamma_over_beta", columns="alpha_over_beta", values="kappa_max_valid")
    plt.figure(figsize=(8, 6))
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
    plt.title(r"Max valid $\kappa$: error $<10^{-6}$")
    plt.tight_layout()
    fig_out = os.path.join(OUT_DIR, "kappa_max_valid_heatmap.pdf")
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
