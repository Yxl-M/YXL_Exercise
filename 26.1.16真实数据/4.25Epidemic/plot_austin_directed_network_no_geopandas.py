import os
import zipfile
from pathlib import Path

import pandas as pd
import shapefile  # pyshp
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


# ============================================================
# Austin commuting network plotter with ARROWS (NO geopandas)
# Requires: pandas, matplotlib, pyshp
# Install:
#   pip install pandas matplotlib pyshp
# ============================================================

# -------------------------
# User settings
# -------------------------
ZIP_PATH = r"/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.25Epidemic/Austin.zip"   # 改成你的 Austin.zip 路径
EXTRACT_DIR = r"/Users/yuanxianglai/PycharmProjects/Exercise/26.1.16真实数据/4.25Epidemic/Austin_extracted"  # 解压目录
OUT_DIR = EXTRACT_DIR

# 只绘制通勤人数不小于该阈值的边；值越大，图越清晰
MIN_FLOW = 100

# 是否绘制社区边界底图
DRAW_POLYGONS = True

# 是否绘制节点点位
DRAW_NODE_POINTS = True

# 是否保存节点地图（只画社区边界 + 节点）
SAVE_NODE_MAP = True

# 是否保存网络图（社区边界 + 节点 + 有向箭头边）
SAVE_NETWORK_MAP = True

NODE_MAP_NAME = "austin_node_map_no_geopandas.png"
NETWORK_MAP_NAME = "austin_directed_network_no_selfloops_no_geopandas.png"

FIGSIZE = (10, 10)
BOUNDARY_LINEWIDTH = 0.5
NODE_SIZE = 6
NODE_ALPHA = 0.9

# 箭头绘图参数
EDGE_ALPHA = 0.22
EDGE_LW_MIN = 0.25
EDGE_LW_MAX = 2.0
ARROW_MUTATION_SCALE_MIN = 6    # 箭头大小最小值
ARROW_MUTATION_SCALE_MAX = 14   # 箭头大小最大值
CURVATURE = 0.08                # 双向边时的小弯曲程度，0 表示直线
SHRINK_POINTS = 4               # 箭头头尾离节点的收缩（单位：points）
MAX_PLOTTED_EDGES = None        # None 表示不额外限制；可设为 1000 之类减少拥挤


# ============================================================
# Utility functions
# ============================================================
def find_file(root_dir: str, target_name: str):
    """Recursively find a file by name."""
    root_path = Path(root_dir)
    for path in root_path.rglob(target_name):
        return str(path)
    return None


def ensure_extracted(zip_path: str, extract_dir: str):
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)


def clean_geoid(value, width=11):
    """Convert tract id to zero-padded string."""
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(width)


def polygon_centroid_from_points(points):
    """
    Compute polygon centroid using the shoelace formula.
    If polygon is degenerate, fall back to bbox center.
    points: list of (x, y), preferably closed or open ring.
    """
    if not points:
        return None

    ring = points[:]
    if len(ring) == 1:
        return ring[0]

    if ring[0] != ring[-1]:
        ring = ring + [ring[0]]

    area2 = 0.0
    cx = 0.0
    cy = 0.0

    for i in range(len(ring) - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        cross = x1 * y2 - x2 * y1
        area2 += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross

    if abs(area2) < 1e-12:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)

    cx /= (3.0 * area2)
    cy /= (3.0 * area2)
    return (cx, cy)


def shape_to_rings(shape_obj):
    """Split a pyshp polygon shape into rings using parts indices."""
    points = shape_obj.points
    parts = list(shape_obj.parts) + [len(points)]
    rings = []
    for i in range(len(parts) - 1):
        start = parts[i]
        end = parts[i + 1]
        ring = points[start:end]
        if ring:
            rings.append(ring)
    return rings


def representative_xy_from_shape(shape_obj):
    """
    Use centroid of the largest ring as a node position.
    This is stable enough for plotting network edges.
    """
    rings = shape_to_rings(shape_obj)
    if not rings:
        return None

    # choose the longest ring (usually exterior boundary)
    ring = max(rings, key=len)
    return polygon_centroid_from_points(ring)


# ============================================================
# Data readers
# ============================================================
def read_nodes_from_shapefile(nodes_shp_path: str):
    """
    Read node polygons and attributes with pyshp.
    Returns:
      - node_records: list of dicts with id/county/zip/shape/xy
      - node_xy: dict node_id -> (x, y)
      - bbox: overall bbox (xmin, ymin, xmax, ymax)
    """
    sf = shapefile.Reader(nodes_shp_path, encoding="ISO-8859-1")
    fields = [f[0] for f in sf.fields[1:]]

    node_records = []
    node_xy = {}

    xmin_all = float("inf")
    ymin_all = float("inf")
    xmax_all = float("-inf")
    ymax_all = float("-inf")

    for sr in sf.iterShapeRecords():
        rec_values = sr.record
        rec = dict(zip(fields, rec_values))
        node_id = clean_geoid(rec.get("id"))
        xy = representative_xy_from_shape(sr.shape)

        if xy is None:
            continue

        xmin, ymin, xmax, ymax = sr.shape.bbox
        xmin_all = min(xmin_all, xmin)
        ymin_all = min(ymin_all, ymin)
        xmax_all = max(xmax_all, xmax)
        ymax_all = max(ymax_all, ymax)

        item = {
            "id": node_id,
            "county": rec.get("county"),
            "zip": rec.get("zip"),
            "shape": sr.shape,
            "x": xy[0],
            "y": xy[1],
        }
        node_records.append(item)
        node_xy[node_id] = xy

    bbox = (xmin_all, ymin_all, xmax_all, ymax_all)
    return node_records, node_xy, bbox


def read_edges(edges_csv_path: str):
    edges = pd.read_csv(edges_csv_path)

    # Remove unnamed index-like first column if present
    first_col = str(edges.columns[0])
    if first_col.startswith("Unnamed") or first_col == "":
        edges = edges.drop(columns=[edges.columns[0]])

    edges["origin"] = edges["origin"].map(clean_geoid)
    edges["destination"] = edges["destination"].map(clean_geoid)
    edges["S000"] = pd.to_numeric(edges["S000"], errors="coerce").fillna(0)
    return edges


# ============================================================
# Plotters
# ============================================================
def plot_polygons(ax, node_records, boundary_linewidth=0.5):
    for rec in node_records:
        rings = shape_to_rings(rec["shape"])
        for ring in rings:
            xs = [p[0] for p in ring]
            ys = [p[1] for p in ring]
            ax.plot(xs, ys, linewidth=boundary_linewidth, color="black")


def plot_node_points(ax, node_records, node_size=6, node_alpha=0.9):
    xs = [rec["x"] for rec in node_records]
    ys = [rec["y"] for rec in node_records]
    ax.scatter(xs, ys, s=node_size, alpha=node_alpha, color="black", zorder=3)


def prepare_directed_edges(edges_df, node_xy, min_flow=50, max_plotted_edges=None):
    """
    Filter edges for plotting and annotate whether the reverse edge exists.
    """
    df = edges_df[(edges_df["origin"] != edges_df["destination"]) & (edges_df["S000"] > 0)].copy()
    df = df[df["S000"] >= min_flow].copy()
    df = df[
        df["origin"].isin(node_xy.keys()) &
        df["destination"].isin(node_xy.keys())
    ].copy()

    if df.empty:
        return df

    if max_plotted_edges is not None and len(df) > max_plotted_edges:
        df = df.sort_values("S000", ascending=False).head(max_plotted_edges).copy()

    directed_pairs = set(zip(df["origin"], df["destination"]))
    has_reverse = []
    for o, d in zip(df["origin"], df["destination"]):
        has_reverse.append((d, o) in directed_pairs)

    df["has_reverse"] = has_reverse
    return df


def add_arrow(ax, x1, y1, x2, y2, lw, alpha, mutation_scale, curved=False):
    """
    Draw one arrow from (x1, y1) to (x2, y2).
    """
    if curved:
        connstyle = f"arc3,rad={CURVATURE}"
    else:
        connstyle = "arc3,rad=0"

    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        alpha=alpha,
        color="tab:blue",
        shrinkA=SHRINK_POINTS,
        shrinkB=SHRINK_POINTS,
        connectionstyle=connstyle,
        zorder=2,
    )
    ax.add_patch(arrow)


def plot_directed_edges(
    ax,
    edges_df,
    node_xy,
    min_flow=50,
    alpha=0.22,
    lw_min=0.25,
    lw_max=2.0,
    arrow_scale_min=6,
    arrow_scale_max=14,
    max_plotted_edges=None,
):
    plot_edges_df = prepare_directed_edges(
        edges_df=edges_df,
        node_xy=node_xy,
        min_flow=min_flow,
        max_plotted_edges=max_plotted_edges,
    )

    if plot_edges_df.empty:
        print(f"[WARN] No edges remain after filtering with MIN_FLOW={min_flow}.")
        return plot_edges_df

    wmin = float(plot_edges_df["S000"].min())
    wmax = float(plot_edges_df["S000"].max())

    for _, row in plot_edges_df.iterrows():
        x1, y1 = node_xy[row["origin"]]
        x2, y2 = node_xy[row["destination"]]
        w = float(row["S000"])

        if wmax > wmin:
            frac = (w - wmin) / (wmax - wmin)
            lw = lw_min + (lw_max - lw_min) * frac
            arrow_scale = arrow_scale_min + (arrow_scale_max - arrow_scale_min) * frac
        else:
            lw = (lw_min + lw_max) / 2.0
            arrow_scale = (arrow_scale_min + arrow_scale_max) / 2.0

        # If reverse edge also exists, use a curved arrow so both directions are visible.
        curved = bool(row["has_reverse"])
        add_arrow(
            ax=ax,
            x1=x1, y1=y1,
            x2=x2, y2=y2,
            lw=lw,
            alpha=alpha,
            mutation_scale=arrow_scale,
            curved=curved,
        )

    return plot_edges_df


# ============================================================
# Main
# ============================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.exists(ZIP_PATH):
        raise FileNotFoundError(f"ZIP not found: {ZIP_PATH}")

    print("[1/5] Extracting zip...")
    ensure_extracted(ZIP_PATH, EXTRACT_DIR)

    print("[2/5] Finding files...")
    nodes_shp_path = find_file(EXTRACT_DIR, "city_network_nodes.shp")
    edges_csv_path = find_file(EXTRACT_DIR, "city_network_edges.csv")

    if nodes_shp_path is None:
        raise FileNotFoundError("Could not find city_network_nodes.shp in extracted folder.")
    if edges_csv_path is None:
        raise FileNotFoundError("Could not find city_network_edges.csv in extracted folder.")

    print("Nodes SHP:", nodes_shp_path)
    print("Edges CSV:", edges_csv_path)

    print("[3/5] Reading nodes...")
    node_records, node_xy, bbox = read_nodes_from_shapefile(nodes_shp_path)
    xmin, ymin, xmax, ymax = bbox

    print(f"Number of nodes: {len(node_records)}")

    print("[4/5] Reading edges...")
    edges = read_edges(edges_csv_path)
    n_raw = len(edges)
    n_no_self = int((edges["origin"] != edges["destination"]).sum())
    n_positive = int(((edges["origin"] != edges["destination"]) & (edges["S000"] > 0)).sum())

    print(f"Raw edges: {n_raw}")
    print(f"Edges after removing self-loops: {n_no_self}")
    print(f"Edges after removing self-loops and zero weights: {n_positive}")

    # -------- Node map --------
    if SAVE_NODE_MAP:
        print("[5/5] Saving node map...")
        fig, ax = plt.subplots(figsize=FIGSIZE)
        if DRAW_POLYGONS:
            plot_polygons(ax, node_records, boundary_linewidth=BOUNDARY_LINEWIDTH)
        if DRAW_NODE_POINTS:
            plot_node_points(ax, node_records, node_size=NODE_SIZE, node_alpha=NODE_ALPHA)

        ax.set_title(f"Austin node map (n={len(node_records)})")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect("equal")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        plt.tight_layout()

        node_map_path = os.path.join(OUT_DIR, NODE_MAP_NAME)
        plt.savefig(node_map_path, dpi=300)
        plt.close(fig)
        print("Saved:", node_map_path)

    # -------- Directed Network map --------
    if SAVE_NETWORK_MAP:
        print("Saving directed network map...")
        fig, ax = plt.subplots(figsize=FIGSIZE)

        if DRAW_POLYGONS:
            plot_polygons(ax, node_records, boundary_linewidth=BOUNDARY_LINEWIDTH)

        plotted_edges = plot_directed_edges(
            ax=ax,
            edges_df=edges,
            node_xy=node_xy,
            min_flow=MIN_FLOW,
            alpha=EDGE_ALPHA,
            lw_min=EDGE_LW_MIN,
            lw_max=EDGE_LW_MAX,
            arrow_scale_min=ARROW_MUTATION_SCALE_MIN,
            arrow_scale_max=ARROW_MUTATION_SCALE_MAX,
            max_plotted_edges=MAX_PLOTTED_EDGES,
        )

        if DRAW_NODE_POINTS:
            plot_node_points(ax, node_records, node_size=NODE_SIZE, node_alpha=NODE_ALPHA)

        ax.set_title(
            f"Austin directed commuting network (no self-loops, edge weight S000 >= {MIN_FLOW}, plotted edges={len(plotted_edges)})"
        )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect("equal")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        plt.tight_layout()

        network_map_path = os.path.join(OUT_DIR, NETWORK_MAP_NAME)
        plt.savefig(network_map_path, dpi=300)
        plt.close(fig)
        print("Saved:", network_map_path)

    print("Done.")


if __name__ == "__main__":
    main()
