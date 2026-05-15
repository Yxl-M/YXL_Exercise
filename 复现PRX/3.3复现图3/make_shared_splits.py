#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
生成 Fig.3 三种方法共用的 5-fold 划分。

说明
----
- 三种方法（L1+CV, MDL, MDL+SBM）必须读取同一份 splits，
  才能公平比较 held-out log-likelihood。
- 这里按“列”切分，也就是对投票 sessions 做 5-fold。
- 输出：
  1) shared_splits_5fold_seed1.npz
  2) shared_splits_summary.csv
"""

import os
os.environ["MPLBACKEND"] = "Agg"

from pathlib import Path
import json
import numpy as np
import pandas as pd

# ============================================================
# 固定路径
# ============================================================
NPZ_PATH = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.2图3/votes_2007_2010_cleaned_N623_M619.npz"
OUTROOT = r"/Users/yuanxianglai/PycharmProjects/Exercise/复现PRX/3.3复现图3/3.3图3"

SEED = 1
N_FOLDS = 5


def make_outdir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_votes(npz_path: str):
    z = np.load(npz_path, allow_pickle=True)
    X = z["X"].astype(np.int8) if "X" in z.files else z[z.files[0]].astype(np.int8)
    meta = {k: z[k] for k in z.files if k != "X"}
    return X, meta


def make_5folds(m: int, seed: int = 1, n_folds: int = 5):
    rng = np.random.default_rng(seed)
    idx = np.arange(m)
    rng.shuffle(idx)
    chunks = np.array_split(idx, n_folds)

    folds = []
    for k in range(n_folds):
        test_idx = np.sort(chunks[k])
        train_idx = np.sort(np.setdiff1d(idx, test_idx, assume_unique=False))
        folds.append((train_idx, test_idx))
    return folds


def main():
    outroot = make_outdir(OUTROOT)
    X, _ = load_votes(NPZ_PATH)
    N, M = X.shape

    folds = make_5folds(M, seed=SEED, n_folds=N_FOLDS)

    save_dict = {
        "seed": np.array([SEED], dtype=int),
        "n_folds": np.array([N_FOLDS], dtype=int),
        "n_nodes": np.array([N], dtype=int),
        "n_samples": np.array([M], dtype=int),
    }

    rows = []
    for i, (tr, te) in enumerate(folds, start=1):
        save_dict[f"fold_{i}_train"] = tr.astype(int)
        save_dict[f"fold_{i}_test"] = te.astype(int)
        rows.append({
            "fold": i,
            "train_size": int(len(tr)),
            "test_size": int(len(te)),
            "test_min": int(te.min()),
            "test_max": int(te.max()),
        })

    split_path = outroot / f"shared_splits_{N_FOLDS}fold_seed{SEED}.npz"
    np.savez_compressed(split_path, **save_dict)

    pd.DataFrame(rows).to_csv(outroot / "shared_splits_summary.csv", index=False)

    summary = {
        "npz_path": NPZ_PATH,
        "shape": [int(N), int(M)],
        "seed": SEED,
        "n_folds": N_FOLDS,
        "saved_split_file": str(split_path),
    }
    (outroot / "shared_splits_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=" * 80)
    print("[done] shared splits generated")
    print(f"[data] X.shape = {X.shape}")
    print(f"[save] {split_path}")
    print(f"[save] {outroot / 'shared_splits_summary.csv'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
