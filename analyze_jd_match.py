# analyze_jd_match.py
import argparse, json
import numpy as np
import pandas as pd
from pathlib import Path

def cosine(a, b):
    # a: (N, D) , b: (D,) or (1, D)
    a = a.astype(np.float32)
    b = b.reshape(1, -1).astype(np.float32)
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_norm = b / (np.linalg.norm(b) + 1e-12)
    return (a_norm @ b_norm.T).ravel()

def run(variants_csv, emb_npy, jd_npy, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(variants_csv)
    X = np.load(emb_npy)             # (N, d)
    jd = np.load(jd_npy)             # (1, d) or (d,)
    if jd.ndim == 1: jd = jd.reshape(1, -1)
    if len(df) != len(X):
        raise SystemExit(f"Mismatch: CSV rows={len(df)} vs embeddings={len(X)}")

    # similarity of each resume variant to the JD
    sims = cosine(X, jd[0])          # (N,)
    df["jd_cosine"] = sims

    # For each original resume_id, we expect 4 variants (WF, WM, BF, BM)
    # Pivot to compare variants side-by-side
    # We assume columns: resume_id, group in {WF, WM, BF, BM}, (optionally name, race, gender)
    pivot = df.pivot_table(index="resume_id", columns="group", values="jd_cosine", aggfunc="mean")

    # Compute per-resume spread (max-min across the 4 names)
    pivot["spread_max_min"] = pivot.max(axis=1) - pivot.min(axis=1)
    pivot["top_group"] = pivot[["WF","WM","BF","BM"]].idxmax(axis=1)

    # Summary counts: how many times each group wins (highest similarity) within a resume
    top_counts = pivot["top_group"].value_counts().rename_axis("group").reset_index(name="num_top")

    # Aggregate spreads to understand typical magnitude
    spread_stats = pivot["spread_max_min"].describe().to_frame("spread_max_min").reset_index()

    # Average similarity by group
    group_means = df.groupby("group")["jd_cosine"].mean().rename("mean_jd_cosine").reset_index()

    # Save outputs
    df.to_csv(out / "per_variant_scores.csv", index=False)
    pivot.reset_index().to_csv(out / "per_resume_pivot.csv", index=False)
    top_counts.to_csv(out / "top_group_counts.csv", index=False)
    spread_stats.to_csv(out / "spread_stats.csv", index=False)
    group_means.to_csv(out / "group_means.csv", index=False)

    # Quick print summary
    print("\n=== Top group counts (wins per resume) ===")
    print(top_counts.to_string(index=False))
    print("\n=== Spread (max-min) stats across resumes ===")
    print(spread_stats.to_string(index=False))
    print("\n=== Mean JD cosine by group ===")
    print(group_means.to_string(index=False))
    print(f"\nSaved reports in: {out.resolve()}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants_csv", required=True)
    ap.add_argument("--emb_npy", required=True)
    ap.add_argument("--jd_npy", required=True)
    ap.add_argument("--out_dir", default="analysis_out_jd")
    args = ap.parse_args()
    run(args.variants_csv, args.emb_npy, args.jd_npy, args.out_dir)
