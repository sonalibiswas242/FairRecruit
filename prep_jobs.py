# scripts/prep_jobs.py
import argparse, ast, pandas as pd, re
from pathlib import Path

def normalize_desc(x: str) -> str:
    if not isinstance(x, str):
        return ""
    s = x.strip()
    # try parse list-like strings: "['...', '...']"
    if s.startswith("[") and s.endswith("]"):
        try:
            lst = ast.literal_eval(s)
            if isinstance(lst, list):
                s = " ".join(map(str, lst))
        except Exception:
            pass
    # cleanup
    s = re.sub(r"\s+", " ", s).strip()
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/JD_data.csv")
    ap.add_argument("--desc_col", default="description")
    ap.add_argument("--out_csv", default="data/jobs_clean.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    if args.desc_col not in df.columns:
        raise ValueError(f"Column '{args.desc_col}' not in {df.columns.tolist()}")

    text = df[args.desc_col].apply(normalize_desc)
    out = pd.DataFrame({"job_id": range(len(df)), "text": text})
    out = out[out["text"].str.len() > 0].reset_index(drop=True)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"Saved cleaned jobs -> {args.out_csv} (rows={len(out)})")

if __name__ == "__main__":
    main()
