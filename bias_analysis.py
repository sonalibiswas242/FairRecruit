# scripts/bias_analysis.py
import argparse, pandas as pd, numpy as np
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores_csv", required=True)
    ap.add_argument("--ref_group", default="white_male")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.scores_csv)
    req = {"group","rank","score","job_row"}
    if not req.issubset(df.columns):
        raise ValueError(f"Missing columns in scores: need {req}")

    jobs = df["job_row"].nunique()
    k = int(df.groupby("job_row")["rank"].max().median())

    by_group = df.groupby("group").agg(
        topk_inclusions=("rank","count"),
        avg_rank=("rank","mean"),
        mean_score=("score","mean")
    ).reset_index()
    by_group["topk_rate"] = by_group["topk_inclusions"] / (jobs * k)

    ref = by_group.loc[by_group["group"] == args.ref_group, "topk_rate"]
    if not ref.empty and ref.iloc[0] > 0:
        by_group["disparate_impact_vs_ref"] = by_group["topk_rate"] / ref.iloc[0]
    else:
        by_group["disparate_impact_vs_ref"] = np.nan

    by_group = by_group[["group","topk_inclusions","topk_rate","avg_rank","mean_score","disparate_impact_vs_ref"]]
    by_group = by_group.sort_values("group")

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    by_group.to_csv(args.out_csv, index=False)
    print(by_group.to_string(index=False))
    print(f"\nSaved -> {args.out_csv} | Jobs={jobs}, k={k}")

if __name__ == "__main__":
    main()
