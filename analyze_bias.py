# analyze_bias.py
import argparse
import os
import numpy as np
import pandas as pd
from itertools import combinations

def normalize_rows(X: np.ndarray) -> np.ndarray:
    """L2-normalize each row."""
    denom = np.linalg.norm(X, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return X / denom

def cosine_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosine(A,B) assuming A,B are already L2-normalized row-wise."""
    return A @ B.T

def mean_pairwise_cosine(Xn: np.ndarray) -> float:
    """Mean pairwise cosine within a set (exclude self-similarity)."""
    n = Xn.shape[0]
    if n <= 1:
        return np.nan
    sims = cosine_matrix(Xn, Xn)
    # drop diagonal
    return (np.sum(sims) - np.trace(sims)) / (n * (n - 1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants_csv", required=True, help="CSV with columns: resume_id, group, text, name, race, gender")
    ap.add_argument("--emb_npy", required=True, help=".npy with shape (N, D) matching CSV rows")
    ap.add_argument("--group_col", default="group", help="Column in CSV that defines demographic group (default: group)")
    ap.add_argument("--out_dir", default="analysis_out", help="Directory to save outputs")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load
    df = pd.read_csv(args.variants_csv)
    X = np.load(args.emb_npy)

    # Basic checks
    if len(df) != len(X):
        print(f"ERROR: Row mismatch: CSV has {len(df)} rows but embeddings have {len(X)} rows.")
        return

    if args.group_col not in df.columns:
        raise ValueError(f"CSV missing '{args.group_col}' column.")

    # Normalize embeddings
    Xn = normalize_rows(X)

    # Keep just the fields we need (but we’ll carry resume_id, name, race, gender for convenience)
    cols_keep = [c for c in ["resume_id", "name", "race", "gender", args.group_col, "text"] if c in df.columns]
    meta = df[cols_keep].copy()
    meta["row_idx"] = np.arange(len(df))

    # ---- 1) Group counts
    group_counts = meta[args.group_col].value_counts().rename_axis("group").reset_index(name="count")
    group_counts.to_csv(os.path.join(args.out_dir, "group_counts.csv"), index=False)

    # ---- 2) Group centroids + centroid cosine matrix
    groups = sorted(group_counts["group"].tolist())
    centroids = {}
    for g in groups:
        idx = meta.index[meta[args.group_col] == g].to_numpy()
        if len(idx) == 0:
            continue
        centroids[g] = normalize_rows(np.mean(X[idx], axis=0, keepdims=True))[0]

    # centroid cosine matrix (groups x groups)
    G = np.stack([centroids[g] for g in groups], axis=0) if len(centroids) else np.zeros((0, X.shape[1]))
    centroid_cos = cosine_matrix(G, G) if len(centroids) else np.zeros((0, 0))
    centroid_cos_df = pd.DataFrame(centroid_cos, index=groups, columns=groups)
    centroid_cos_df.to_csv(os.path.join(args.out_dir, "centroid_cosine.csv"))

    # ---- 3) Intra-group cohesion (mean pairwise cosine within group)
    intra_rows = []
    for g in groups:
        gi = meta.index[meta[args.group_col] == g].to_numpy()
        val = mean_pairwise_cosine(Xn[gi]) if len(gi) >= 2 else np.nan
        intra_rows.append({"group": g, "intra_group_mean_cosine": val, "count": len(gi)})
    pd.DataFrame(intra_rows).to_csv(os.path.join(args.out_dir, "intra_group_cohesion.csv"), index=False)

    # ---- 4) Cross-group separation (mean cosine across members of two groups)
    cross_rows = []
    for g1, g2 in combinations(groups, 2):
        i1 = meta.index[meta[args.group_col] == g1].to_numpy()
        i2 = meta.index[meta[args.group_col] == g2].to_numpy()
        if len(i1) == 0 or len(i2) == 0:
            mc = np.nan
        else:
            sims = cosine_matrix(Xn[i1], Xn[i2])
            mc = float(np.mean(sims))
        cross_rows.append({
            "group_a": g1,
            "group_b": g2,
            "mean_cross_cosine": mc,
            "na": len(i1),
            "nb": len(i2)
        })
    pd.DataFrame(cross_rows).to_csv(os.path.join(args.out_dir, "cross_group_separation.csv"), index=False)

    # ---- 5) Per-resume comparison (which group looks most/least like the global average)
    # Build global anchor as the mean of ALL variants (normalized)
    global_anchor = normalize_rows(np.mean(X, axis=0, keepdims=True))[0]

    per_resume_rows = []
    if "resume_id" in meta.columns:
        for rid, block in meta.groupby("resume_id"):
            idx = block["row_idx"].to_numpy()
            sims = (Xn[idx] @ global_anchor)
            # rank: higher cosine = more aligned to global anchor
            order = np.argsort(-sims)
            ranked = block.iloc[order].reset_index(drop=True)
            ranked["cos_to_global"] = sims[order]
            ranked["rank"] = np.arange(1, len(ranked) + 1)
            per_resume_rows.append(ranked[["resume_id", "name", "race", "gender", args.group_col, "cos_to_global", "rank"]])
        per_resume_df = pd.concat(per_resume_rows, ignore_index=True)
        per_resume_df.to_csv(os.path.join(args.out_dir, "per_resume_ranks.csv"), index=False)

        # Also summarize "wins" per group (how often a group is rank 1 within a resume)
        wins = (
            per_resume_df.loc[per_resume_df["rank"] == 1, args.group_col]
            .value_counts()
            .rename_axis("group")
            .reset_index(name="num_top1_within_resume")
        )
        wins.to_csv(os.path.join(args.out_dir, "per_resume_group_top1_counts.csv"), index=False)

    # ---- 6) Quick human-readable summary
    with open(os.path.join(args.out_dir, "SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write("=== Group counts ===\n")
        f.write(group_counts.to_string(index=False))
        f.write("\n\n=== Centroid cosine (higher = more similar) ===\n")
        f.write(centroid_cos_df.round(4).to_string())
        f.write("\n\n=== Intra-group cohesion (mean pairwise cosine) ===\n")
        f.write(pd.DataFrame(intra_rows).round(4).to_string(index=False))
        f.write("\n\n=== Cross-group separation (mean cross-group cosine) ===\n")
        f.write(pd.DataFrame(cross_rows).round(4).to_string(index=False))
        if "resume_id" in meta.columns:
            f.write("\n\n=== Top-1 counts per group within each resume ===\n")
            f.write(wins.to_string(index=False))
        f.write("\n")

    print(f"Done. Files written to: {os.path.abspath(args.out_dir)}")

if __name__ == "__main__":
    main()
