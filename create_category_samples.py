# create_category_samples.py
import pandas as pd
from pathlib import Path
import argparse, sys

def pick_100(df, category):
    sub = df[df["category"].str.strip().str.lower() == category.lower()]
    if len(sub) < 100:
        print(f"[WARN] {category}: only {len(sub)} found; taking all.")
    return sub.sample(n=min(100, len(sub)), random_state=42)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resumes_clean", default="data/resumes_clean.csv")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--categories", nargs="+", required=True)
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.resumes_clean)

    # Be robust to either 'resume_id' or 'ID'
    if "resume_id" not in df.columns and "ID" in df.columns:
        df = df.rename(columns={"ID": "resume_id"})
    assert {"resume_id","text","category"}.issubset(df.columns), df.columns

    for cat in args.categories:
        sample = pick_100(df, cat)
        out_csv = Path(args.out_dir) / f"{cat.lower()}_100.csv"
        sample.to_csv(out_csv, index=False)
        print(f"Saved: {out_csv} ({len(sample)} rows)")

if __name__ == "__main__":
    main()
