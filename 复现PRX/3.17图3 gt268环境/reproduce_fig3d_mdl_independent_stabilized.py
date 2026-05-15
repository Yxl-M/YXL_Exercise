
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Independent (no graph_tool) MDL-inspired reconstruction helper for Fig. 3(d).

Important:
- This is an independent heuristic implementation inspired by the paper and by the
  graph-tool reconstruction workflow, but it is NOT a line-by-line clone of graph_tool.
- The key modifications in this version are specifically aimed at stabilizing training:
  * best-state checkpointing
  * rollback on bad jumps
  * safer weight/theta quantization
  * sign-aware weight quantization
  * early stopping by no-improvement patience
  * JSON-safe output serialization

The script trains on folds of an N x M vote matrix X with entries in {-1, 0, 1},
reconstructs an undirected weighted graph W and node biases theta, and evaluates
several held-out pseudologlikelihood score conventions.

Author: OpenAI assistant
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


# =========================
# JSON helpers
# =========================

def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# =========================
# Numerics
# =========================

def log1p_2cosh_stable(h: np.ndarray) -> np.ndarray:
    a = np.abs(h)
    # log(1 + 2 cosh(h)) = a + log(exp(-a) + 1 + exp(-2a))
    return a + np.log(np.exp(-a) + 1.0 + np.exp(-2.0 * a))


def probs_from_field(h: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.abs(h)
    eh = np.exp(h - a)
    emh = np.exp(-h - a)
    z = np.exp(-a) + eh + emh
    p0 = np.exp(-a) / z
    pp = eh / z
    pm = emh / z
    return pm, p0, pp


def mean_and_var_from_field(h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pm, _, pp = probs_from_field(h)
    mean = pp - pm
    second = pp + pm
    var = second - mean * mean
    return mean, var


def neg_pseudoll_from_field(x: np.ndarray, h: np.ndarray) -> float:
    return float(np.sum(log1p_2cosh_stable(h) - x * h, dtype=np.float64))


def pair_score_matrix(x: np.ndarray) -> np.ndarray:
    # raw pair score; dense but manageable for N=623
    m = x.shape[1]
    s = (x @ x.T).astype(np.float64) / max(m, 1)
    np.fill_diagonal(s, 0.0)
    return s


def row_independent_baseline_ll(x_test: np.ndarray, x_train: np.ndarray) -> float:
    # 3-state independent-row baseline using empirical per-row frequencies from train
    n, mt = x_test.shape
    out = 0.0
    for i in range(n):
        row = x_train[i]
        p_neg = np.mean(row == -1)
        p_zero = np.mean(row == 0)
        p_pos = np.mean(row == 1)
        eps = 1e-12
        p_neg = max(p_neg, eps)
        p_zero = max(p_zero, eps)
        p_pos = max(p_pos, eps)
        probs = {-1: p_neg, 0: p_zero, 1: p_pos}
        out += sum(math.log(probs[int(v)]) for v in x_test[i])
    return out


# =========================
# Quantization
# =========================

def quantize_1d_dp(values: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple 1D weighted k-means-like quantization using equal-count initialization and Lloyd updates.
    Robust enough for this script; not exact DP optimal, but deterministic and stable.
    Returns:
        centers_sorted, labels
    """
    if values.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.int64)
    if k <= 1:
        center = np.array([float(np.mean(values))], dtype=np.float64)
        labels = np.zeros(values.shape[0], dtype=np.int64)
        return center, labels

    vals = np.asarray(values, dtype=np.float64).copy()
    order = np.argsort(vals)
    svals = vals[order]
    n = svals.size

    # equal-count initialization
    cuts = np.linspace(0, n, k + 1, dtype=int)
    centers = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b <= a:
            centers.append(svals[a])
        else:
            centers.append(float(np.mean(svals[a:b])))
    centers = np.array(centers, dtype=np.float64)

    for _ in range(20):
        dist = np.abs(svals[:, None] - centers[None, :])
        slabels = np.argmin(dist, axis=1)
        new_centers = centers.copy()
        for j in range(k):
            mask = (slabels == j)
            if np.any(mask):
                new_centers[j] = float(np.mean(svals[mask]))
        new_centers = np.sort(new_centers)
        if np.allclose(new_centers, centers, atol=1e-10, rtol=0):
            centers = new_centers
            break
        centers = new_centers

    dist = np.abs(vals[:, None] - centers[None, :])
    labels = np.argmin(dist, axis=1)
    return centers, labels


def sign_aware_weight_quantization(
    weights: np.ndarray,
    max_total_cats: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quantize weights while preserving sign structure as much as possible:
    - positive and negative weights are quantized separately
    - prevents catastrophic collapse to a single cross-sign category
    Returns quantized weights and unique centers used.
    """
    w = np.asarray(weights, dtype=np.float64).copy()
    if w.size == 0:
        return w, np.array([], dtype=np.float64)

    pos_idx = np.where(w > 0)[0]
    neg_idx = np.where(w < 0)[0]
    zero_idx = np.where(w == 0)[0]

    # Allocate categories by proportion, but preserve at least 1 per nonempty sign block.
    pos_k = 0
    neg_k = 0
    nonzero_count = len(pos_idx) + len(neg_idx)

    if nonzero_count == 0:
        return w, np.array([0.0], dtype=np.float64)

    if len(pos_idx) > 0 and len(neg_idx) > 0:
        pos_k = max(1, round(max_total_cats * len(pos_idx) / nonzero_count))
        neg_k = max(1, max_total_cats - pos_k)
        pos_k = min(pos_k, len(np.unique(w[pos_idx])))
        neg_k = min(neg_k, len(np.unique(w[neg_idx])))
        if pos_k + neg_k > max_total_cats:
            if pos_k >= neg_k:
                pos_k -= 1
            else:
                neg_k -= 1
        pos_k = max(pos_k, 1)
        neg_k = max(neg_k, 1)
    elif len(pos_idx) > 0:
        pos_k = min(max_total_cats, len(np.unique(w[pos_idx])))
    elif len(neg_idx) > 0:
        neg_k = min(max_total_cats, len(np.unique(w[neg_idx])))

    centers_used = []

    if len(pos_idx) > 0:
        centers_p, labels_p = quantize_1d_dp(w[pos_idx], max(1, pos_k))
        w[pos_idx] = centers_p[labels_p]
        centers_used.extend(centers_p.tolist())

    if len(neg_idx) > 0:
        centers_n, labels_n = quantize_1d_dp(w[neg_idx], max(1, neg_k))
        w[neg_idx] = centers_n[labels_n]
        centers_used.extend(centers_n.tolist())

    if len(zero_idx) > 0:
        w[zero_idx] = 0.0

    centers_used = np.array(sorted(set(round(float(c), 12) for c in centers_used if abs(c) > 0)), dtype=np.float64)
    return w, centers_used


def theta_quantization(theta: np.ndarray, max_cats: int) -> Tuple[np.ndarray, np.ndarray]:
    theta = np.asarray(theta, dtype=np.float64).copy()
    k = min(max_cats, len(np.unique(theta)))
    if k <= 1:
        c = float(np.mean(theta))
        return np.full_like(theta, c), np.array([c], dtype=np.float64)
    centers, labels = quantize_1d_dp(theta, k)
    qtheta = centers[labels]
    return qtheta, centers


# =========================
# Model state
# =========================

@dataclass
class ModelState:
    n: int
    edges: List[Tuple[int, int]]
    w: np.ndarray              # shape (E,)
    theta: np.ndarray          # shape (N,)
    edge_set: set
    # caches
    W_dense: np.ndarray | None = None
    H_train: np.ndarray | None = None
    mean_train: np.ndarray | None = None
    var_train: np.ndarray | None = None

    def copy(self) -> "ModelState":
        return ModelState(
            n=self.n,
            edges=list(self.edges),
            w=self.w.copy(),
            theta=self.theta.copy(),
            edge_set=set(self.edge_set),
            W_dense=None if self.W_dense is None else self.W_dense.copy(),
            H_train=None if self.H_train is None else self.H_train.copy(),
            mean_train=None if self.mean_train is None else self.mean_train.copy(),
            var_train=None if self.var_train is None else self.var_train.copy(),
        )


# =========================
# Build / cache
# =========================

def build_dense_W(n: int, edges: Sequence[Tuple[int, int]], w: np.ndarray) -> np.ndarray:
    W = np.zeros((n, n), dtype=np.float64)
    for (idx, (i, j)) in enumerate(edges):
        wij = float(w[idx])
        W[i, j] = wij
        W[j, i] = wij
    return W


def refresh_cache(state: ModelState, x_train: np.ndarray) -> None:
    state.W_dense = build_dense_W(state.n, state.edges, state.w)
    state.H_train = state.theta[:, None] + state.W_dense @ x_train
    state.mean_train, state.var_train = mean_and_var_from_field(state.H_train)


def neg_pseudoll_train(state: ModelState, x_train: np.ndarray) -> float:
    if state.H_train is None:
        refresh_cache(state, x_train)
    return neg_pseudoll_from_field(x_train, state.H_train)


def model_description_length(
    state: ModelState,
    x_train: np.ndarray,
    qbits_x: float,
    qbits_t: float,
    edge_param_penalty: float,
    theta_param_penalty: float,
    weight_quant_strength: float,
    theta_quant_strength: float,
) -> Tuple[float, Dict[str, float]]:
    negpll = neg_pseudoll_train(state, x_train)

    e = len(state.edges)
    active_weights = np.abs(state.w[np.abs(state.w) > 1e-15])
    kx = len(np.unique(np.round(state.w[np.abs(state.w) > 1e-15], 12))) if active_weights.size > 0 else 0
    kt = len(np.unique(np.round(state.theta, 12)))

    # lightweight MDL-inspired penalties
    pen_edges = edge_param_penalty * e
    pen_wcats = qbits_x * kx
    pen_tcats = qbits_t * kt
    pen_theta = theta_param_penalty * state.n

    # small extra penalty to avoid extremely large parameters as cheap compensation
    pen_amp_w = weight_quant_strength * float(np.sum(np.abs(state.w), dtype=np.float64))
    pen_amp_t = theta_quant_strength * float(np.sum(np.abs(state.theta), dtype=np.float64))

    total = negpll + pen_edges + pen_wcats + pen_tcats + pen_theta + pen_amp_w + pen_amp_t
    parts = {
        "negPLL": float(negpll),
        "pen_edges": float(pen_edges),
        "pen_wcats": float(pen_wcats),
        "pen_tcats": float(pen_tcats),
        "pen_theta": float(pen_theta),
        "pen_amp_w": float(pen_amp_w),
        "pen_amp_t": float(pen_amp_t),
        "E": int(e),
        "Kx": int(kx),
        "Kt": int(kt),
    }
    return float(total), parts


# =========================
# Initialization
# =========================

def initial_theta_from_data(x_train: np.ndarray, theta_clip: float, max_theta_cats: int) -> Tuple[np.ndarray, np.ndarray]:
    # empirical mean vote per deputy
    m = np.mean(x_train, axis=1)
    # map into a bounded field; tanh inverse style but robust
    m = np.clip(m, -0.95, 0.95)
    raw = np.arctanh(m / max(np.max(np.abs(m)) + 1e-6, 1.0))
    raw = np.clip(raw, -theta_clip, theta_clip)
    theta, tvals = theta_quantization(raw, max_theta_cats)
    return theta, tvals


def build_initial_state(x_train: np.ndarray, args: argparse.Namespace) -> ModelState:
    n = x_train.shape[0]
    theta, _ = initial_theta_from_data(x_train, args.theta_clip, max(2, min(args.max_theta_cats, 8)))
    state = ModelState(
        n=n,
        edges=[],
        w=np.zeros(0, dtype=np.float64),
        theta=theta,
        edge_set=set(),
    )
    refresh_cache(state, x_train)
    return state


# =========================
# Theta updates
# =========================

def update_theta_newton(
    state: ModelState,
    x_train: np.ndarray,
    theta_clip: float,
    niter: int,
) -> float:
    if state.H_train is None:
        refresh_cache(state, x_train)
    total_delta = 0.0
    n, m = x_train.shape

    for _ in range(niter):
        mean, var = mean_and_var_from_field(state.H_train)
        for i in range(n):
            grad = float(np.sum(mean[i] - x_train[i], dtype=np.float64))
            hess = float(np.sum(var[i], dtype=np.float64)) + 1e-6
            delta = -grad / hess
            delta = float(np.clip(delta, -0.25, 0.25))
            if abs(delta) < 1e-12:
                continue
            state.theta[i] = float(np.clip(state.theta[i] + delta, -theta_clip, theta_clip))
            state.H_train[i] += delta
            total_delta += abs(delta)
        state.mean_train, state.var_train = mean_and_var_from_field(state.H_train)
    return total_delta


# =========================
# Active-set proposals
# =========================

def propose_new_edges(
    state: ModelState,
    x_train: np.ndarray,
    top_add: int,
) -> List[Tuple[int, int, float]]:
    """
    Use residual correlation to rank missing edges.
    """
    if state.H_train is None or state.mean_train is None:
        refresh_cache(state, x_train)

    residual = x_train - state.mean_train
    s = (residual @ x_train.T).astype(np.float64) / max(x_train.shape[1], 1)
    s = 0.5 * (s + s.T)
    np.fill_diagonal(s, 0.0)

    n = x_train.shape[0]
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in state.edge_set:
                continue
            score = float(s[i, j])
            candidates.append((abs(score), i, j, score))

    candidates.sort(key=lambda t: t[0], reverse=True)
    out = [(i, j, score) for _, i, j, score in candidates[:top_add]]
    return out


def weakest_existing_edges(state: ModelState, top_existing: int) -> List[int]:
    if len(state.edges) == 0:
        return []
    order = np.argsort(np.abs(state.w))
    return order[:min(top_existing, len(order))].tolist()


# =========================
# Weight refit on active set
# =========================

def refine_active_weights(
    state: ModelState,
    x_train: np.ndarray,
    sweep_niter: int,
    weight_clip: float,
) -> int:
    """
    Coordinate Newton updates for active symmetric edge weights.
    Returns number of actually moved edges.
    """
    if state.H_train is None or state.mean_train is None or state.var_train is None:
        refresh_cache(state, x_train)

    moves = 0
    m = x_train.shape[1]

    for _ in range(sweep_niter):
        mean, var = mean_and_var_from_field(state.H_train)
        for eidx, (i, j) in enumerate(state.edges):
            xi = x_train[i]
            xj = x_train[j]
            resid_i = mean[i] - xi
            resid_j = mean[j] - xj

            grad = float(np.dot(resid_i, xj) + np.dot(resid_j, xi))
            hess = float(np.dot(var[i], xj * xj) + np.dot(var[j], xi * xi)) + 1e-6

            delta = -grad / hess
            delta = float(np.clip(delta, -0.2, 0.2))
            if abs(delta) < 1e-10:
                continue

            new_w = float(np.clip(state.w[eidx] + delta, -weight_clip, weight_clip))
            delta_eff = new_w - float(state.w[eidx])
            if abs(delta_eff) < 1e-10:
                continue

            state.w[eidx] = new_w
            state.H_train[i] += delta_eff * xj
            state.H_train[j] += delta_eff * xi
            moves += 1

        state.mean_train, state.var_train = mean_and_var_from_field(state.H_train)

    return moves


# =========================
# Quantization accept/reject
# =========================

def try_quantize_weights(
    state: ModelState,
    x_train: np.ndarray,
    args: argparse.Namespace,
    current_L: float,
) -> Tuple[ModelState, float, bool]:
    if len(state.edges) == 0:
        return state, current_L, False

    cand = state.copy()
    q_w, centers = sign_aware_weight_quantization(cand.w, args.max_weight_cats)

    # safety: do not allow all active weights to collapse to one category unless it truly improves
    uniq_nonzero = np.unique(np.round(q_w[np.abs(q_w) > 1e-15], 12))
    if len(uniq_nonzero) == 0:
        return state, current_L, False

    cand.w = q_w
    refresh_cache(cand, x_train)
    Lq, _ = model_description_length(
        cand, x_train,
        qbits_x=args.qbits_x, qbits_t=args.qbits_t,
        edge_param_penalty=args.edge_param_penalty,
        theta_param_penalty=args.theta_param_penalty,
        weight_quant_strength=args.weight_quant_strength,
        theta_quant_strength=args.theta_quant_strength,
    )

    if Lq <= current_L + args.accept_tol:
        return cand, Lq, True
    return state, current_L, False


def try_quantize_theta(
    state: ModelState,
    x_train: np.ndarray,
    args: argparse.Namespace,
    current_L: float,
) -> Tuple[ModelState, float, bool]:
    cand = state.copy()
    q_theta, _ = theta_quantization(cand.theta, args.max_theta_cats)

    # clip after quantization, just in case
    q_theta = np.clip(q_theta, -args.theta_clip, args.theta_clip)
    cand.theta = q_theta
    refresh_cache(cand, x_train)
    Lq, _ = model_description_length(
        cand, x_train,
        qbits_x=args.qbits_x, qbits_t=args.qbits_t,
        edge_param_penalty=args.edge_param_penalty,
        theta_param_penalty=args.theta_param_penalty,
        weight_quant_strength=args.weight_quant_strength,
        theta_quant_strength=args.theta_quant_strength,
    )
    if Lq <= current_L + args.accept_tol:
        return cand, Lq, True
    return state, current_L, False


# =========================
# State edits
# =========================

def add_edges_with_initial_weights(
    state: ModelState,
    proposals: Sequence[Tuple[int, int, float]],
    init_scale: float,
) -> ModelState:
    cand = state.copy()
    for i, j, score in proposals:
        if (i, j) in cand.edge_set:
            continue
        w0 = float(np.clip(init_scale * score, -0.25, 0.25))
        cand.edges.append((i, j))
        cand.w = np.append(cand.w, w0)
        cand.edge_set.add((i, j))
    return cand


def prune_edge_indices(state: ModelState, remove_idx: Sequence[int]) -> ModelState:
    if len(remove_idx) == 0:
        return state.copy()
    remove_set = set(remove_idx)
    new_edges = []
    new_w = []
    new_edge_set = set()
    for idx, ((i, j), wij) in enumerate(zip(state.edges, state.w)):
        if idx in remove_set:
            continue
        new_edges.append((i, j))
        new_w.append(float(wij))
        new_edge_set.add((i, j))
    cand = state.copy()
    cand.edges = new_edges
    cand.w = np.array(new_w, dtype=np.float64)
    cand.edge_set = new_edge_set
    cand.W_dense = None
    cand.H_train = None
    cand.mean_train = None
    cand.var_train = None
    return cand


# =========================
# Logging helpers
# =========================

def theta_info(theta: np.ndarray) -> Dict[str, float | int | np.ndarray]:
    theta = np.asarray(theta, dtype=np.float64)
    tvals = np.unique(np.round(theta, 12))
    q = np.quantile(theta, [0.05, 0.5, 0.95])
    return {
        "min": float(theta.min()),
        "max": float(theta.max()),
        "std": float(theta.std()),
        "q05": float(q[0]),
        "q50": float(q[1]),
        "q95": float(q[2]),
        "Kt": int(len(tvals)),
        "theta_unique": int(len(tvals)),
        "tvals": tvals,
    }


def preview_values(arr: np.ndarray, head: int = 8, tail: int = 8) -> str:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size <= head + tail:
        return np.array2string(arr, precision=5, separator=", ")
    left = np.array2string(arr[:head], precision=5, separator=", ")
    right = np.array2string(arr[-tail:], precision=5, separator=", ")
    return f"{left[:-1]}, ..., {right[1:]}"


def print_theta_line(prefix: str, info: Dict[str, float | int | np.ndarray]) -> None:
    print(
        f"{prefix}theta[min,max,std,q05,q50,q95]="
        f"({info['min']:.4g},{info['max']:.4g},{info['std']:.4g},"
        f"{info['q05']:.4g},{info['q50']:.4g},{info['q95']:.4g})  "
        f"Kt={info['Kt']}  theta_unique={info['theta_unique']}  "
        f"tvals_preview={preview_values(np.asarray(info['tvals']))}"
    )


# =========================
# Held-out scoring
# =========================

def heldout_scores(x_test: np.ndarray, state: ModelState) -> Dict[str, float]:
    if state.W_dense is None:
        raise RuntimeError("State cache missing W_dense")
    h = state.theta[:, None] + state.W_dense @ x_test
    all_terms = x_test * h - log1p_2cosh_stable(h)

    mask = (x_test != 0)
    nonzero_3 = all_terms[mask]

    # binary renormalized on nonzero entries
    a = np.abs(h)
    log2cosh = a + np.log1p(np.exp(-2.0 * a))
    nonzero_2_terms = (x_test * h - log2cosh)[mask]

    return {
        "explicit_all_sum": float(np.sum(all_terms, dtype=np.float64)),
        "explicit_nonzero_3state_sum": float(np.sum(nonzero_3, dtype=np.float64)),
        "explicit_nonzero_2state_sum": float(np.sum(nonzero_2_terms, dtype=np.float64)),
        "explicit_all_mean_per_selected": float(np.mean(all_terms)),
        "explicit_nonzero_3state_mean_per_selected": float(np.mean(nonzero_3)) if nonzero_3.size else float("nan"),
        "explicit_nonzero_2state_mean_per_selected": float(np.mean(nonzero_2_terms)) if nonzero_2_terms.size else float("nan"),
        "explicit_all_mean_over_columns": float(np.sum(all_terms) / x_test.shape[1]),
        "explicit_nonzero_3state_mean_over_columns": float(np.sum(nonzero_3) / x_test.shape[1]),
        "explicit_nonzero_2state_mean_over_columns": float(np.sum(nonzero_2_terms) / x_test.shape[1]),
        "counts_all": int(x_test.size),
        "counts_nonzero": int(np.sum(mask)),
        "counts_pos": int(np.sum(x_test == 1)),
        "counts_neg": int(np.sum(x_test == -1)),
    }


def add_baselines_to_scores(scores: Dict[str, float], x_train: np.ndarray, x_test: np.ndarray, theta: np.ndarray) -> Dict[str, float]:
    out = dict(scores)

    all_count = float(x_test.size)
    nonzero_mask = (x_test != 0)
    nz_count = float(np.sum(nonzero_mask))

    out["baseline_uniform_all_sum"] = float(all_count * math.log(1.0 / 3.0))
    out["baseline_uniform_nonzero_3state_sum"] = float(nz_count * math.log(1.0 / 3.0))
    out["baseline_uniform_nonzero_2state_sum"] = float(nz_count * math.log(0.5))
    out["baseline_independent_row_sum"] = float(row_independent_baseline_ll(x_test, x_train))

    # theta-only 3-state model
    h0 = theta[:, None] + 0.0 * x_test
    theta_only_all = x_test * h0 - log1p_2cosh_stable(h0)
    theta_only_nz = theta_only_all[nonzero_mask]
    out["baseline_theta_only_all_sum"] = float(np.sum(theta_only_all, dtype=np.float64))
    out["baseline_theta_only_nonzero_sum"] = float(np.sum(theta_only_nz, dtype=np.float64))

    out["delta_all_minus_uniform_all"] = out["explicit_all_sum"] - out["baseline_uniform_all_sum"]
    out["delta_all_minus_independent_row"] = out["explicit_all_sum"] - out["baseline_independent_row_sum"]
    out["delta_all_minus_theta_only"] = out["explicit_all_sum"] - out["baseline_theta_only_all_sum"]
    out["delta_nonzero_3state_minus_uniform_nonzero_3state"] = (
        out["explicit_nonzero_3state_sum"] - out["baseline_uniform_nonzero_3state_sum"]
    )
    out["delta_nonzero_2state_minus_uniform_nonzero_2state"] = (
        out["explicit_nonzero_2state_sum"] - out["baseline_uniform_nonzero_2state_sum"]
    )
    out["delta_nonzero_3state_minus_theta_only_nonzero"] = (
        out["explicit_nonzero_3state_sum"] - out["baseline_theta_only_nonzero_sum"]
    )
    return out


# =========================
# Training loop
# =========================

def one_outer_round(
    state: ModelState,
    x_train: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[ModelState, float, Dict[str, float], int]:
    """
    One outer search round:
    - propose additions
    - optionally prune weak edges
    - local refit
    - theta update
    - quantization if improving
    Returns:
      candidate_state, candidate_L, parts, moves
    """
    base = state.copy()
    refresh_cache(base, x_train)
    current_L, parts0 = model_description_length(
        base, x_train,
        qbits_x=args.qbits_x, qbits_t=args.qbits_t,
        edge_param_penalty=args.edge_param_penalty,
        theta_param_penalty=args.theta_param_penalty,
        weight_quant_strength=args.weight_quant_strength,
        theta_quant_strength=args.theta_quant_strength,
    )

    # propose additions from residual correlation
    proposals = propose_new_edges(base, x_train, top_add=args.top_add)
    cand = add_edges_with_initial_weights(base, proposals, init_scale=args.init_weight_scale)

    # prune weakest existing edges when graph gets too dense
    if len(cand.edges) > args.target_soft_edges:
        remove_idx = weakest_existing_edges(cand, top_existing=args.prune_batch)
        cand = prune_edge_indices(cand, remove_idx)

    refresh_cache(cand, x_train)

    # local refit
    moves = refine_active_weights(cand, x_train, sweep_niter=args.sweep_niter, weight_clip=args.weight_clip)
    update_theta_newton(cand, x_train, theta_clip=args.theta_clip, niter=args.theta_update_niter)

    # clip theta to avoid blowup compensation
    cand.theta = np.clip(cand.theta, -args.theta_clip, args.theta_clip)
    refresh_cache(cand, x_train)

    # quantization only if it helps
    Lcand, parts = model_description_length(
        cand, x_train,
        qbits_x=args.qbits_x, qbits_t=args.qbits_t,
        edge_param_penalty=args.edge_param_penalty,
        theta_param_penalty=args.theta_param_penalty,
        weight_quant_strength=args.weight_quant_strength,
        theta_quant_strength=args.theta_quant_strength,
    )

    cand, Lcand, _ = try_quantize_weights(cand, x_train, args, Lcand)
    cand, Lcand, _ = try_quantize_theta(cand, x_train, args, Lcand)

    Lcand, parts = model_description_length(
        cand, x_train,
        qbits_x=args.qbits_x, qbits_t=args.qbits_t,
        edge_param_penalty=args.edge_param_penalty,
        theta_param_penalty=args.theta_param_penalty,
        weight_quant_strength=args.weight_quant_strength,
        theta_quant_strength=args.theta_quant_strength,
    )

    return cand, Lcand, parts, moves


def train_one_fold(
    x_train: np.ndarray,
    x_test: np.ndarray,
    args: argparse.Namespace,
    label: str,
) -> Dict[str, object]:
    state = build_initial_state(x_train, args)
    info0 = theta_info(state.theta)
    print(f"  [{label}] after-build:", end=" ")
    print_theta_line("", info0)

    # theta warmup
    for r in range(1, args.theta_data_rounds + 1):
        old_state = state.copy()
        old_L, _ = model_description_length(
            old_state, x_train,
            qbits_x=args.qbits_x, qbits_t=args.qbits_t,
            edge_param_penalty=args.edge_param_penalty,
            theta_param_penalty=args.theta_param_penalty,
            weight_quant_strength=args.weight_quant_strength,
            theta_quant_strength=args.theta_quant_strength,
        )

        update_theta_newton(state, x_train, theta_clip=args.theta_clip, niter=args.theta_data_niter)
        state.theta = np.clip(state.theta, -args.theta_clip, args.theta_clip)
        refresh_cache(state, x_train)
        state, newL, _ = try_quantize_theta(state, x_train, args, old_L)

        dS = newL - old_L
        print(f"    [{label}] theta-data {r:02d}: dS={dS: .6g}")
        print_theta_line("       ", theta_info(state.theta))

        if dS > args.reject_large_positive_jump:
            state = old_state
            refresh_cache(state, x_train)

    # best-state bookkeeping
    refresh_cache(state, x_train)
    best_state = state.copy()
    best_L, best_parts = model_description_length(
        best_state, x_train,
        qbits_x=args.qbits_x, qbits_t=args.qbits_t,
        edge_param_penalty=args.edge_param_penalty,
        theta_param_penalty=args.theta_param_penalty,
        weight_quant_strength=args.weight_quant_strength,
        theta_quant_strength=args.theta_quant_strength,
    )
    best_round = 0
    stall = 0

    history: List[Dict[str, object]] = []

    # outer rounds
    for outer in range(1, args.full_rounds + 1):
        prev_state = state.copy()
        prev_L, _ = model_description_length(
            prev_state, x_train,
            qbits_x=args.qbits_x, qbits_t=args.qbits_t,
            edge_param_penalty=args.edge_param_penalty,
            theta_param_penalty=args.theta_param_penalty,
            weight_quant_strength=args.weight_quant_strength,
            theta_quant_strength=args.theta_quant_strength,
        )

        cand, cand_L, parts, moves = one_outer_round(state, x_train, args)
        dS = cand_L - prev_L

        # hard reject catastrophic jumps or Kx collapse without real improvement
        catastrophic = False
        if dS > args.reject_large_positive_jump:
            catastrophic = True
        if parts["Kx"] <= 1 and cand_L > best_L - args.accept_tol:
            catastrophic = True
        if np.max(np.abs(cand.theta)) > 0.9 * args.theta_clip and cand_L > best_L - args.accept_tol:
            catastrophic = True

        if catastrophic:
            state = prev_state
            refresh_cache(state, x_train)
            stall += 1
        else:
            # allow mild worsening only within a tiny tolerance; otherwise rollback
            if cand_L <= prev_L + args.accept_tol:
                state = cand
                refresh_cache(state, x_train)
                if cand_L < best_L - args.improve_tol:
                    best_state = state.copy()
                    best_L = cand_L
                    best_parts = dict(parts)
                    best_round = outer
                    stall = 0
                else:
                    stall += 1
            else:
                state = prev_state
                refresh_cache(state, x_train)
                stall += 1

        # log whichever state is currently active
        curL, curparts = model_description_length(
            state, x_train,
            qbits_x=args.qbits_x, qbits_t=args.qbits_t,
            edge_param_penalty=args.edge_param_penalty,
            theta_param_penalty=args.theta_param_penalty,
            weight_quant_strength=args.weight_quant_strength,
            theta_quant_strength=args.theta_quant_strength,
        )

        print(
            f"    [{label}] full {outer + 2:02d}: dS={dS: .6g}  "
            f"L={curL: .0f}  negPLL={curparts['negPLL']: .0f}  "
            f"E={curparts['E']}  Kx={curparts['Kx']}  Kt={curparts['Kt']}  moves={moves}"
        )
        print_theta_line("       ", theta_info(state.theta))

        # optional per-round checkpoint
        round_record = {
            "round": outer,
            "dS": float(dS),
            "L_active": float(curL),
            "L_best": float(best_L),
            "E_active": int(curparts["E"]),
            "Kx_active": int(curparts["Kx"]),
            "Kt_active": int(curparts["Kt"]),
            "stall": int(stall),
        }
        history.append(round_record)

        if stall >= args.stall_rounds:
            print(f"    [{label}] early-stop: no meaningful improvement for {stall} rounds.")
            break

    # Evaluate on best state, not final active state
    refresh_cache(best_state, x_train)
    scores = heldout_scores(x_test, best_state)
    scores = add_baselines_to_scores(scores, x_train, x_test, best_state.theta)

    print(f"  [{label}] score/ counts: all={scores['counts_all']}, nonzero={scores['counts_nonzero']}, "
          f"pos={scores['counts_pos']}, neg={scores['counts_neg']}")
    important_order = [
        "explicit_all_sum",
        "explicit_nonzero_3state_sum",
        "explicit_nonzero_2state_sum",
        "explicit_all_mean_per_selected",
        "explicit_nonzero_3state_mean_per_selected",
        "explicit_nonzero_2state_mean_per_selected",
        "explicit_all_mean_over_columns",
        "explicit_nonzero_3state_mean_over_columns",
        "explicit_nonzero_2state_mean_over_columns",
        "baseline_uniform_all_sum",
        "baseline_independent_row_sum",
        "baseline_theta_only_all_sum",
        "delta_all_minus_uniform_all",
        "delta_all_minus_independent_row",
        "delta_all_minus_theta_only",
        "baseline_uniform_nonzero_3state_sum",
        "baseline_uniform_nonzero_2state_sum",
        "baseline_theta_only_nonzero_sum",
        "delta_nonzero_3state_minus_uniform_nonzero_3state",
        "delta_nonzero_2state_minus_uniform_nonzero_2state",
        "delta_nonzero_3state_minus_theta_only_nonzero",
    ]
    for k in important_order:
        print(f"  [{label}] score/ {k:42s} = {scores[k]: .6f}")

    best_info = theta_info(best_state.theta)
    print(
        f"[MDL] best checkpoint used for fold score: round={best_round}, "
        f"L={best_L:.6f}, E={best_parts['E']}, Kx={best_parts['Kx']}, "
        f"Kt={best_parts['Kt']}, theta_std={best_info['std']:.6f}, "
        f"theta_unique={best_info['theta_unique']}"
    )

    return {
        "best_state": {
            "edges": list(best_state.edges),
            "weights": best_state.w.copy(),
            "theta": best_state.theta.copy(),
            "W_dense": best_state.W_dense.copy(),
        },
        "best_round": int(best_round),
        "best_L": float(best_L),
        "best_parts": dict(best_parts),
        "best_theta_info": best_info,
        "scores": scores,
        "history": history,
    }


# =========================
# CV / data
# =========================

def make_folds(m: int, n_folds: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(m)
    return list(np.array_split(perm, n_folds))


def load_vote_matrix(path: str, key: str = "") -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    obj = np.load(path, allow_pickle=True)
    if isinstance(obj, np.ndarray):
        x = obj
    else:
        if key and key in obj:
            x = obj[key]
        else:
            if "X" in obj:
                x = obj["X"]
            else:
                # pick first array-like key
                keys = list(obj.keys())
                if len(keys) == 0:
                    raise ValueError("No arrays found in npz file")
                x = obj[keys[0]]
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError("Loaded vote matrix must be 2D")
    x = x.astype(np.int8, copy=False)
    return x


def aggregate_fold_results(fold_results: List[Dict[str, object]]) -> Dict[str, Tuple[float, float]]:
    score_names = list(fold_results[0]["scores"].keys())
    out = {}
    for name in score_names:
        vals = np.array([fr["scores"][name] for fr in fold_results], dtype=np.float64)
        out[name] = (float(np.mean(vals)), float(np.std(vals, ddof=0)))
    return out


# =========================
# CLI
# =========================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Independent no-graph_tool MDL-inspired helper for Fig. 3(d)."
    )
    p.add_argument(
        "--data",
        default="/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz",
        help="Path to vote matrix npz/npy file.",
    )
    p.add_argument("--key", default="X", help="Array key inside npz, if needed.")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--max-folds", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--outdir", default="out_fig3d_mdl_independent")

    # model / optimization
    p.add_argument("--theta-clip", type=float, default=4.0)
    p.add_argument("--theta-data-rounds", type=int, default=2)
    p.add_argument("--theta-data-niter", type=int, default=8)
    p.add_argument("--theta-update-niter", type=int, default=3)
    p.add_argument("--full-rounds", type=int, default=80)
    p.add_argument("--stall-rounds", type=int, default=12)
    p.add_argument("--sweep-niter", type=int, default=2)

    # search behavior
    p.add_argument("--top-add", type=int, default=120)
    p.add_argument("--prune-batch", type=int, default=80)
    p.add_argument("--target-soft-edges", type=int, default=1700)
    p.add_argument("--init-weight-scale", type=float, default=0.60)
    p.add_argument("--weight-clip", type=float, default=0.60)

    # complexity penalties
    p.add_argument("--max-weight-cats", type=int, default=6)
    p.add_argument("--max-theta-cats", type=int, default=8)
    p.add_argument("--qbits-x", type=float, default=16.0)
    p.add_argument("--qbits-t", type=float, default=16.0)
    p.add_argument("--edge-param-penalty", type=float, default=3.0)
    p.add_argument("--theta-param-penalty", type=float, default=0.0)
    p.add_argument("--weight-quant-strength", type=float, default=1.0)
    p.add_argument("--theta-quant-strength", type=float, default=1.0)

    # accept / reject
    p.add_argument("--accept-tol", type=float, default=1e-6)
    p.add_argument("--improve-tol", type=float, default=1e-3)
    p.add_argument("--reject-large-positive-jump", type=float, default=50.0)

    return p.parse_args()


# =========================
# Main
# =========================

def main() -> None:
    args = parse_args()
    x = load_vote_matrix(args.data, key=args.key)

    print("=" * 120)
    print("[independent no-graph_tool] MDL-inspired Fig. 3(d) helper (stabilized)")
    print(f"[data] path={args.data}")
    print(f"[data] X.shape={x.shape}, unique={sorted(np.unique(x).tolist())}")
    print(
        f"[params] folds={args.folds}, max_folds={args.max_folds}, seed={args.seed}, "
        f"theta_clip={args.theta_clip}, theta_data_rounds={args.theta_data_rounds}, "
        f"theta_data_niter={args.theta_data_niter}, theta_update_niter={args.theta_update_niter}, "
        f"full_rounds={args.full_rounds}, stall_rounds={args.stall_rounds}, "
        f"top_add={args.top_add}, prune_batch={args.prune_batch}, "
        f"target_soft_edges={args.target_soft_edges}, max_weight_cats={args.max_weight_cats}, "
        f"max_theta_cats={args.max_theta_cats}, qbits_x={args.qbits_x}, qbits_t={args.qbits_t}, "
        f"edge_param_penalty={args.edge_param_penalty}, theta_param_penalty={args.theta_param_penalty}, "
        f"weight_quant_strength={args.weight_quant_strength}, theta_quant_strength={args.theta_quant_strength}, "
        f"reject_large_positive_jump={args.reject_large_positive_jump}"
    )
    print("-" * 120)

    os.makedirs(args.outdir, exist_ok=True)

    folds = make_folds(x.shape[1], args.folds, args.seed)
    fold_results = []

    for fi, test_idx in enumerate(folds[:args.max_folds]):
        train_idx = np.setdiff1d(np.arange(x.shape[1]), test_idx, assume_unique=False)
        x_train = x[:, train_idx]
        x_test = x[:, test_idx]
        label = f"MDL/fold{fi}"
        print(f"[MDL] fold {fi + 1}/{args.max_folds}: trainM={x_train.shape[1]}  testM={x_test.shape[1]}  seed={args.seed}")
        res = train_one_fold(x_train, x_test, args, label=label)
        fold_results.append(res)

        print(
            f"[MDL] fold {fi + 1} done: "
            f"raw-all={res['scores']['explicit_all_sum']:.6f}, "
            f"raw-nonzero2={res['scores']['explicit_nonzero_2state_sum']:.6f}, "
            f"per-entry={res['scores']['explicit_all_mean_per_selected']:.6f}, "
            f"E={res['best_parts']['E']}, Kx={res['best_parts']['Kx']}, "
            f"Kt={res['best_parts']['Kt']}, "
            f"theta_std={res['best_theta_info']['std']:.6f}, "
            f"theta_unique={res['best_theta_info']['theta_unique']}"
        )

    aggregate = aggregate_fold_results(fold_results)

    summary = {
        "meta": {
            "script": os.path.basename(__file__),
            "note": "Independent stabilized MDL-inspired implementation; best-train-checkpoint is scored, not last state.",
            "args": vars(args),
            "data_shape": list(x.shape),
            "unique_values": sorted(np.unique(x).tolist()),
        },
        "results": {
            "MDL": {
                "fold_results": fold_results,
                "aggregate_scores": aggregate,
            }
        },
    }

    json_path = os.path.join(args.outdir, "summary_fig3d_mdl_independent_stabilized.json")
    npz_path = os.path.join(args.outdir, "summary_fig3d_mdl_independent_stabilized.npz")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(summary), f, ensure_ascii=False, indent=2)

    # Store only compact numeric summaries in NPZ
    np.savez_compressed(
        npz_path,
        explicit_all_sum=np.array([fr["scores"]["explicit_all_sum"] for fr in fold_results], dtype=np.float64),
        explicit_nonzero_3state_sum=np.array([fr["scores"]["explicit_nonzero_3state_sum"] for fr in fold_results], dtype=np.float64),
        explicit_nonzero_2state_sum=np.array([fr["scores"]["explicit_nonzero_2state_sum"] for fr in fold_results], dtype=np.float64),
        best_L=np.array([fr["best_L"] for fr in fold_results], dtype=np.float64),
        best_E=np.array([fr["best_parts"]["E"] for fr in fold_results], dtype=np.int32),
        best_Kx=np.array([fr["best_parts"]["Kx"] for fr in fold_results], dtype=np.int32),
        best_Kt=np.array([fr["best_parts"]["Kt"] for fr in fold_results], dtype=np.int32),
        best_round=np.array([fr["best_round"] for fr in fold_results], dtype=np.int32),
    )

    print("=" * 120)
    print("[done]")
    print(f"[save] json -> {json_path}")
    print(f"[save] npz  -> {npz_path}")
    print("[MDL] aggregate score paths:")
    for k, (mu, sd) in aggregate.items():
        if k.startswith("counts_"):
            continue
        print(f"  {k:44s} = {mu:.6f} ± {sd:.6f}")


if __name__ == "__main__":
    main()
