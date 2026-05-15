#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Directed Austin commuting-network steady-state field distribution on the
original city_network_nodes shapefile geometry.

This script uses the files you already have:

  city_network_edges.csv
  city_network_nodes.shp
  city_network_nodes.shx
  city_network_nodes.dbf
  city_network_nodes.prj
  city_network_nodes.cpg

The shapefile contains the true node geometries and an id field:
  id = Census tract / node id, matching origin and destination in city_network_edges.csv

Therefore the plotted field distribution is one-to-one with the original
Austin commuting zones. Stronger field = darker region.

Network definition:
  W[i, j] = S000 commuters from origin i to destination j
  origin == destination rows are removed
  directed W is used
  no symmetrization

Fixed parameters:
  beta = 1
  alpha / beta = 0.0003
  gamma / beta = 0.0003
  kappa = 30000
"""

import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from matplotlib import cm, colors

try:
    import shapefile  # pyshp
except Exception as e:
    raise ImportError(
        "This script requires pyshp. Install it with:\n"
        "  pip install pyshp\n"
        "or:\n"
        "  conda install -c conda-forge pyshp"
    ) from e

try:
    from scipy.linalg import lu_factor, lu_solve
    HAS_SCIPY_LU = True
except Exception:
    HAS_SCIPY_LU = False


# ============================================================
# User settings
# ============================================================

BASE_DIR = Path("/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.25Epidemic")

CITY_EDGE_CSV = BASE_DIR / "Austin_extracted/Austin/city_network_edges.csv"

# This is the node polygon shapefile that produced your Austin node map.
# Put .shp/.shx/.dbf/.prj/.cpg in the same directory.
CITY_NODE_SHP = BASE_DIR / "Austin_extracted/Austin/city_network_nodes.shp"

OUT_DIR = BASE_DIR / "results_city_directed_phi_shapefile_alpha_gamma_0p0003_kappa30000"

BETA = 1.0
ALPHA_OVER_BETA = 3.0e-4
GAMMA_OVER_BETA = 3.0e-4
KAPPA_TARGET = 30000.0

FIXED_POINT_TOL = 1e-11
FIXED_POINT_MAX_ITER = 8000
FIXED_POINT_DAMPING = 0.5
KAPPA_CONTINUATION = [0.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 20000.0, 30000.0]

# Plot controls
FIGSIZE = (10, 9)
CMAP_NAME = "Greys"        # larger phi -> darker
BOUNDARY_LINEWIDTH = 0.45
BOUNDARY_COLOR = "black"
TOP_LABEL_COUNT = 12
DRAW_NODE_POINTS = True
NODE_POINT_SIZE = 7

DRAW_TOP_EDGES = False     # set True if you want to overlay strongest directed commuter links
EDGE_THRESHOLD_S000 = 100
MAX_EDGES_TO_DRAW = 800
EDGE_ALPHA = 0.12
EDGE_LINEWIDTH = 0.35


# ============================================================
# Path fallback helpers
# ============================================================

def resolve_path(primary_path: Path, fallback_name: str) -> Path:
    """
    Use configured absolute path if it exists; otherwise try same directory as this script.
    """
    primary_path = Path(primary_path)
    if primary_path.exists():
        return primary_path

    fallback = Path(__file__).resolve().parent / fallback_name
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        f"Cannot find required file.\n"
        f"Configured path: {primary_path}\n"
        f"Fallback path:   {fallback}\n"
        "Please edit CITY_EDGE_CSV or CITY_NODE_SHP at the top of this script."
    )


# ============================================================
# Shapefile geometry functions
# ============================================================

def polygon_centroid_from_points(points):
    """
    Approximate centroid from polygon vertices using the shoelace formula.
    If geometry is degenerate, fall back to mean coordinate.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) == 0:
        return np.nan, np.nan
    if len(pts) < 3:
        return float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))

    x = pts[:, 0]
    y = pts[:, 1]

    if not (x[0] == x[-1] and y[0] == y[-1]):
        x = np.r_[x, x[0]]
        y = np.r_[y, y[0]]

    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    area2 = cross.sum()

    if abs(area2) < 1e-14:
        return float(np.mean(x[:-1])), float(np.mean(y[:-1]))

    cx = ((x[:-1] + x[1:]) * cross).sum() / (3.0 * area2)
    cy = ((y[:-1] + y[1:]) * cross).sum() / (3.0 * area2)
    return float(cx), float(cy)


def shape_parts_as_polygons(shape):
    """
    Convert a pyshp polygon shape into a list of Nx2 coordinate arrays.
    Multi-part polygons are returned as multiple arrays.
    """
    points = shape.points
    parts = list(shape.parts) + [len(points)]
    polygons = []
    for a, b in zip(parts[:-1], parts[1:]):
        part_points = points[a:b]
        if len(part_points) >= 3:
            polygons.append(np.asarray(part_points, dtype=float))
    return polygons


def load_node_shapefile(shp_path: Path):
    """
    Load city_network_nodes shapefile.
    Required field: id
    Returns:
      node_shape_dict[node_id] = list of polygon arrays
      node_coord_df with centroid x/y
      shape_stats
    """
    shp_path = resolve_path(shp_path, "city_network_nodes.shp")
    reader = shapefile.Reader(str(shp_path))

    fields = [f[0] for f in reader.fields[1:]]
    if "id" not in fields:
        raise ValueError(
            f"Shapefile must contain an 'id' field. Available fields: {fields}"
        )
    id_idx = fields.index("id")

    node_shapes = {}
    centroid_rows = []

    for sr in reader.iterShapeRecords():
        rec = sr.record
        node_id = str(rec[id_idx])
        shp = sr.shape

        polygons = shape_parts_as_polygons(shp)
        if len(polygons) == 0:
            continue

        # Use the largest part for centroid calculation.
        # For these tracts there is usually one part; this is robust for multipart cases.
        largest = max(polygons, key=lambda arr: len(arr))
        cx, cy = polygon_centroid_from_points(largest)

        # Fallback to bbox center if needed.
        if not (np.isfinite(cx) and np.isfinite(cy)):
            xmin, ymin, xmax, ymax = shp.bbox
            cx = 0.5 * (xmin + xmax)
            cy = 0.5 * (ymin + ymax)

        node_shapes[node_id] = polygons
        centroid_rows.append((node_id, cx, cy))

    coord_df = pd.DataFrame(centroid_rows, columns=["node_id", "x", "y"])
    coord_df["node_id"] = coord_df["node_id"].astype(str)

    stats = {
        "shapefile_path": str(shp_path),
        "num_shapes": int(len(node_shapes)),
        "fields": fields,
    }
    return node_shapes, coord_df, stats


# ============================================================
# Network loading
# ============================================================

def load_directed_commuting_matrix(edge_csv: Path, shapefile_node_ids):
    """
    Build directed W from origin, destination, S000.
    The node order is taken from shapefile IDs so the field aligns one-to-one with geometry.
    """
    edge_csv = resolve_path(edge_csv, "city_network_edges.csv")
    df = pd.read_csv(edge_csv)

    required = {"origin", "destination", "S000"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Edge CSV missing required columns: {sorted(missing)}")

    df = df[["origin", "destination", "S000"]].copy()
    df["origin"] = df["origin"].astype(str)
    df["destination"] = df["destination"].astype(str)
    df["S000"] = pd.to_numeric(df["S000"], errors="coerce").fillna(0.0)

    shapefile_node_ids = sorted(map(str, shapefile_node_ids))
    nodes_in_edges = sorted(set(df["origin"]).union(set(df["destination"])))

    missing_from_shape = sorted(set(nodes_in_edges).difference(set(shapefile_node_ids)))
    missing_from_edges = sorted(set(shapefile_node_ids).difference(set(nodes_in_edges)))

    if missing_from_shape:
        raise ValueError(
            f"{len(missing_from_shape)} edge nodes are missing from shapefile geometry.\n"
            f"First missing: {missing_from_shape[:20]}"
        )

    if missing_from_edges:
        print(
            f"[Warning] {len(missing_from_edges)} shapefile nodes are not present in the edge list. "
            "They will be excluded from W."
        )

    # Keep exactly the network nodes in edge file, but ordered by shapefile id for stable matching.
    node_ids = [nid for nid in shapefile_node_ids if nid in set(nodes_in_edges)]
    node_to_idx = {node: i for i, node in enumerate(node_ids)}
    N = len(node_ids)

    raw_rows = len(df)
    raw_positive_rows = int((df["S000"] > 0).sum())
    self_rows = int(((df["origin"] == df["destination"]) & (df["S000"] > 0)).sum())

    df_edges = df[(df["origin"] != df["destination"]) & (df["S000"] > 0)].copy()

    W = np.zeros((N, N), dtype=float)
    for row in df_edges.itertuples(index=False):
        if row.origin not in node_to_idx or row.destination not in node_to_idx:
            continue
        i = node_to_idx[row.origin]
        j = node_to_idx[row.destination]
        W[i, j] += float(row.S000)

    np.fill_diagonal(W, 0.0)

    stats = {
        "edge_csv_path": str(edge_csv),
        "N": int(N),
        "raw_rows": int(raw_rows),
        "raw_positive_rows": int(raw_positive_rows),
        "self_loop_rows_dropped": int(self_rows),
        "directed_edges_after_drop": int(np.count_nonzero(W > 0)),
        "out_strength_min": float(W.sum(axis=1).min()),
        "out_strength_mean": float(W.sum(axis=1).mean()),
        "out_strength_max": float(W.sum(axis=1).max()),
        "in_strength_min": float(W.sum(axis=0).min()),
        "in_strength_mean": float(W.sum(axis=0).mean()),
        "in_strength_max": float(W.sum(axis=0).max()),
    }

    return W, node_ids, df_edges, stats


# ============================================================
# Model functions
# ============================================================

def spectral_radius_general(W):
    vals = np.linalg.eigvals(W)
    return float(np.max(np.abs(vals)))


def stationary_distribution_lstsq(P):
    """
    Solve P.T p = p, sum(p)=1.
    """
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


def free_random_walk_objects_directed(W):
    out_strength = W.sum(axis=1)
    if np.any(out_strength <= 0):
        bad = np.where(out_strength <= 0)[0]
        raise ValueError(
            "Some nodes have zero out-strength, so P0 cannot be row-normalized. "
            f"First bad indices: {bad[:20]}"
        )

    P0 = W / out_strength[:, None]
    pi = stationary_distribution_lstsq(P0)
    return P0, pi


def transition_matrix(W, phi, kappa):
    """
    P_ij(phi) = W_ij exp(kappa * phi_j) / sum_l W_il exp(kappa * phi_l).
    Stable row-wise implementation.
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


def solve_A_factory(A):
    if HAS_SCIPY_LU:
        lu, piv = lu_factor(A)
        return lambda b: lu_solve((lu, piv), b)
    return lambda b: np.linalg.solve(A, b)


def nonlinear_steady_state_continuation(W, alpha, beta, gamma, kappa_schedule,
                                         tol=1e-11, max_iter=8000, damping=0.5):
    """
    Solve the nonlinear steady state by continuation in kappa.
    """
    N = W.shape[0]
    _, pi = free_random_walk_objects_directed(W)

    A_field = beta * np.eye(N) - alpha * W
    solve_A = solve_A_factory(A_field)

    p = pi.copy()
    phi = solve_A(gamma * p)

    history = []
    for kappa in kappa_schedule:
        converged = False
        last_diff = np.inf

        for it in range(1, max_iter + 1):
            P = transition_matrix(W, phi, kappa)
            p_new = stationary_distribution_lstsq(P)
            phi_new = solve_A(gamma * p_new)

            p_next = (1.0 - damping) * p + damping * p_new
            p_next = np.maximum(p_next, 0.0)
            p_next /= p_next.sum()

            phi_next = (1.0 - damping) * phi + damping * phi_new

            diff = max(np.linalg.norm(phi_next - phi, 2), np.linalg.norm(p_next - p, 1))
            p, phi = p_next, phi_next
            last_diff = diff

            if diff < tol:
                converged = True
                break

        history.append({
            "kappa": float(kappa),
            "iterations": int(it),
            "converged": bool(converged),
            "final_diff": float(last_diff),
            "phi_min": float(phi.min()),
            "phi_mean": float(phi.mean()),
            "phi_max": float(phi.max()),
        })

        print(
            f"  kappa={kappa:>9g} | iterations={it:>5d} | "
            f"converged={converged} | diff={last_diff:.3e} | phi_max={phi.max():.6e}"
        )

        if not converged:
            raise RuntimeError(
                f"Continuation failed to converge at kappa={kappa}. "
                f"Last diff={last_diff:.6e}. "
                "Try increasing FIXED_POINT_MAX_ITER or reducing FIXED_POINT_DAMPING."
            )

    return p, phi, history


# ============================================================
# Output and plotting
# ============================================================

def make_node_output_dataframe(node_ids, coord_df, W, p, phi):
    out_strength = W.sum(axis=1)
    in_strength = W.sum(axis=0)

    df = pd.DataFrame({
        "node_id": node_ids,
        "out_strength": out_strength,
        "in_strength": in_strength,
        "p_infty_nonlinear": p,
        "phi_infty_nonlinear": phi,
    })

    df = df.merge(coord_df, on="node_id", how="left")

    phi_min = float(df["phi_infty_nonlinear"].min())
    phi_max = float(df["phi_infty_nonlinear"].max())

    if phi_max > phi_min:
        df["phi_norm_0_1"] = (df["phi_infty_nonlinear"] - phi_min) / (phi_max - phi_min)
    else:
        df["phi_norm_0_1"] = 0.0

    df = df.sort_values("phi_infty_nonlinear", ascending=False).reset_index(drop=True)
    df["phi_rank"] = np.arange(1, len(df) + 1)
    return df


def save_rank_curve(node_df, out_png, out_pdf):
    sorted_phi = node_df["phi_infty_nonlinear"].values

    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(sorted_phi) + 1), sorted_phi)
    plt.xlabel(r"Node rank sorted by $\phi_\infty$")
    plt.ylabel(r"$\phi_\infty$")
    plt.title(
        r"Steady-state field rank curve, "
        r"$\alpha/\beta=\gamma/\beta=3\times10^{-4}$, $\kappa=30000$"
    )
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()


def plot_phi_on_polygons(node_df, node_shapes, edge_df, out_png, out_pdf):
    """
    Plot each tract polygon filled by phi.
    Stronger phi = darker fill.
    """
    phi_by_node = dict(zip(node_df["node_id"].astype(str), node_df["phi_infty_nonlinear"]))
    coord_by_node = node_df.set_index("node_id")[["x", "y"]]

    patches = []
    patch_values = []

    for node_id, polygons in node_shapes.items():
        node_id = str(node_id)
        if node_id not in phi_by_node:
            continue
        for poly in polygons:
            patches.append(MplPolygon(poly, closed=True))
            patch_values.append(phi_by_node[node_id])

    patch_values = np.asarray(patch_values, dtype=float)

    fig, ax = plt.subplots(figsize=FIGSIZE)

    norm = colors.Normalize(vmin=float(node_df["phi_infty_nonlinear"].min()),
                            vmax=float(node_df["phi_infty_nonlinear"].max()))
    cmap = cm.get_cmap(CMAP_NAME)

    collection = PatchCollection(
        patches,
        cmap=cmap,
        norm=norm,
        edgecolor=BOUNDARY_COLOR,
        linewidth=BOUNDARY_LINEWIDTH,
        alpha=1.0,
        zorder=1,
    )
    collection.set_array(patch_values)
    ax.add_collection(collection)

    if DRAW_TOP_EDGES:
        ed = edge_df.copy()
        ed["origin"] = ed["origin"].astype(str)
        ed["destination"] = ed["destination"].astype(str)
        ed = ed[ed["S000"] >= EDGE_THRESHOLD_S000]
        ed = ed.sort_values("S000", ascending=False).head(MAX_EDGES_TO_DRAW)

        for row in ed.itertuples(index=False):
            oi = str(row.origin)
            di = str(row.destination)
            if oi in coord_by_node.index and di in coord_by_node.index:
                x0, y0 = coord_by_node.loc[oi, ["x", "y"]]
                x1, y1 = coord_by_node.loc[di, ["x", "y"]]
                ax.plot(
                    [x0, x1], [y0, y1],
                    color="tab:blue",
                    alpha=EDGE_ALPHA,
                    linewidth=EDGE_LINEWIDTH,
                    zorder=2,
                )

    if DRAW_NODE_POINTS:
        ax.scatter(
            node_df["x"].values,
            node_df["y"].values,
            s=NODE_POINT_SIZE,
            color="black",
            zorder=3,
        )

    top_df = node_df.head(TOP_LABEL_COUNT)
    for row in top_df.itertuples(index=False):
        ax.text(row.x, row.y, str(row.node_id), fontsize=7, ha="left", va="bottom", zorder=4)

    cbar = fig.colorbar(collection, ax=ax)
    cbar.set_label(r"Steady-state field $\phi_\infty$; darker = stronger")

    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(
        "Steady-state field distribution on Austin commuting zones\n"
        r"Directed $W_{ij}=S000$, no self-loops, "
        r"$\alpha/\beta=\gamma/\beta=3\times10^{-4}$, $\kappa=30000$"
    )
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    alpha = ALPHA_OVER_BETA * BETA
    gamma = GAMMA_OVER_BETA * BETA
    beta = BETA

    print("\n========== Directed Austin field on original shapefile geometry ==========")
    print(f"beta={beta}")
    print(f"alpha/beta={ALPHA_OVER_BETA}")
    print(f"gamma/beta={GAMMA_OVER_BETA}")
    print(f"kappa target={KAPPA_TARGET}")

    node_shapes, coord_df, shp_stats = load_node_shapefile(CITY_NODE_SHP)
    W, node_ids, edge_df, net_stats = load_directed_commuting_matrix(
        CITY_EDGE_CSV,
        shapefile_node_ids=node_shapes.keys(),
    )

    # Restrict shape dict and coord_df to actual network nodes.
    node_set = set(node_ids)
    node_shapes = {nid: polys for nid, polys in node_shapes.items() if nid in node_set}
    coord_df = coord_df[coord_df["node_id"].isin(node_set)].copy()

    rho_W = spectral_radius_general(W)
    stability_bound = 1.0 / rho_W

    print(f"\nEdge CSV : {net_stats['edge_csv_path']}")
    print(f"Node SHP : {shp_stats['shapefile_path']}")
    print(f"N={W.shape[0]}, directed_edges={net_stats['directed_edges_after_drop']}")
    print(f"raw positive rows={net_stats['raw_positive_rows']}, "
          f"self-loop rows dropped={net_stats['self_loop_rows_dropped']}")
    print(f"out-strength: min={net_stats['out_strength_min']:.6g}, "
          f"mean={net_stats['out_strength_mean']:.6g}, "
          f"max={net_stats['out_strength_max']:.6g}")
    print(f"in-strength : min={net_stats['in_strength_min']:.6g}, "
          f"mean={net_stats['in_strength_mean']:.6g}, "
          f"max={net_stats['in_strength_max']:.6g}")
    print(f"rho(W) = {rho_W:.12g}")
    print(f"Spectral stability condition: alpha/beta < 1/rho(W) = {stability_bound:.12g}")
    print(f"(alpha/beta) * rho(W) = {ALPHA_OVER_BETA * rho_W:.12g}")

    if ALPHA_OVER_BETA * rho_W >= 1.0:
        raise RuntimeError(
            "Chosen alpha/beta is outside the spectral stability region. "
            f"Need alpha/beta < {stability_bound:.12g}"
        )

    print("\nContinuation solve:")
    p, phi, history = nonlinear_steady_state_continuation(
        W,
        alpha,
        beta,
        gamma,
        kappa_schedule=KAPPA_CONTINUATION,
        tol=FIXED_POINT_TOL,
        max_iter=FIXED_POINT_MAX_ITER,
        damping=FIXED_POINT_DAMPING,
    )

    node_df = make_node_output_dataframe(node_ids, coord_df, W, p, phi)

    # Save outputs
    node_csv_out = OUT_DIR / "node_phi_with_shapefile_coordinates.csv"
    node_df.to_csv(node_csv_out, index=False)
    print(f"[Saved] {node_csv_out}")

    hist_csv_out = OUT_DIR / "continuation_history.csv"
    pd.DataFrame(history).to_csv(hist_csv_out, index=False)
    print(f"[Saved] {hist_csv_out}")

    W_out = OUT_DIR / "directed_W_S000_no_selfloops.npy"
    np.save(W_out, W)
    print(f"[Saved] {W_out}")

    node_ids_out = OUT_DIR / "node_ids.csv"
    pd.DataFrame({"node_id": node_ids}).to_csv(node_ids_out, index=False)
    print(f"[Saved] {node_ids_out}")

    fig_png = OUT_DIR / "phi_distribution_on_austin_tract_polygons.png"
    fig_pdf = OUT_DIR / "phi_distribution_on_austin_tract_polygons.pdf"
    plot_phi_on_polygons(node_df, node_shapes, edge_df, fig_png, fig_pdf)
    print(f"[Saved] {fig_png}")
    print(f"[Saved] {fig_pdf}")

    rank_png = OUT_DIR / "phi_rank_curve.png"
    rank_pdf = OUT_DIR / "phi_rank_curve.pdf"
    save_rank_curve(node_df, rank_png, rank_pdf)
    print(f"[Saved] {rank_png}")
    print(f"[Saved] {rank_pdf}")

    metadata = {
        "edge_csv": net_stats["edge_csv_path"],
        "node_shapefile": shp_stats["shapefile_path"],
        "N": int(W.shape[0]),
        "directed_edges": int(net_stats["directed_edges_after_drop"]),
        "rho_W": float(rho_W),
        "alpha_over_beta": float(ALPHA_OVER_BETA),
        "gamma_over_beta": float(GAMMA_OVER_BETA),
        "beta": float(beta),
        "alpha": float(alpha),
        "gamma": float(gamma),
        "kappa_target": float(KAPPA_TARGET),
        "kappa_continuation": list(map(float, KAPPA_CONTINUATION)),
        "fixed_point_tol": float(FIXED_POINT_TOL),
        "fixed_point_max_iter": int(FIXED_POINT_MAX_ITER),
        "fixed_point_damping": float(FIXED_POINT_DAMPING),
        "phi_min": float(phi.min()),
        "phi_mean": float(phi.mean()),
        "phi_max": float(phi.max()),
        "top12_nodes_by_phi": node_df.head(12)[
            ["node_id", "phi_infty_nonlinear", "p_infty_nonlinear", "x", "y"]
        ].to_dict(orient="records"),
        "network_stats": net_stats,
        "shapefile_stats": shp_stats,
    }

    meta_out = OUT_DIR / "run_metadata.json"
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"[Saved] {meta_out}")

    print("\nTop 12 nodes by phi:")
    print(
        node_df[["node_id", "phi_infty_nonlinear", "p_infty_nonlinear", "x", "y"]]
        .head(12)
        .to_string(index=False)
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
