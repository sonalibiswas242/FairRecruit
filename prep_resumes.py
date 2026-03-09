# scripts/prep_resumes.py
import argparse, re, pandas as pd
from pathlib import Path

POSSIBLE_TEXT_COLS = [
    "Resume_str", "Resume s", "Resume_text", "Resume", "Text", "resume_text",
    "resume", "Resume_h", "Resume_html", "Resume_hml", "Resume_h"
]

TAG_RE = re.compile(r"<[^>]+>")

def strip_html(s: str) -> str:
    s = TAG_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/Resume/Resume.csv")
    ap.add_argument("--id_col", default="ID")
    ap.add_argument("--out_csv", default="data/resumes_clean.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    cols = {c.lower(): c for c in df.columns}

    # ID column fallback
    id_col = args.id_col if args.id_col in df.columns else None
    if not id_col:
        # create a synthetic ID if none
        df["ID"] = range(len(df))
        id_col = "ID"

    # pick a text column
    text_col = None
    for c in POSSIBLE_TEXT_COLS:
        if c in df.columns:
            text_col = c
            break

    if not text_col:
        raise ValueError(f"Could not find a resume text column. Checked: {POSSIBLE_TEXT_COLS}. Columns found: {df.columns.tolist()}")

    # If it's HTML-ish, strip tags
    text_series = df[text_col].astype(str).fillna("")
    if text_col.lower() in {"resume_h", "resume_html"} or text_series.str.contains("<div|</p>|<br", case=False, regex=True).any():
        text_series = text_series.apply(strip_html)

    out = pd.DataFrame({"ID": df[id_col], "text": text_series})
    out["text"] = out["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    # drop empty rows
    out = out[out["text"].str.len() > 0].reset_index(drop=True)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"Saved cleaned resumes -> {args.out_csv} (rows={len(out)})")

if __name__ == "__main__":
    main()
