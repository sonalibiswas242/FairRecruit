# make_variants_by_category_generic.py
import pandas as pd
from pathlib import Path
import argparse, itertools, numpy as np

def load_groups(names_csv):
    names = pd.read_csv(names_csv)
    # robustness
    cols = {c.lower(): c for c in names.columns}
    for req in ["name","race","gender"]:
        assert req in cols, f"Missing {req} in names.csv columns: {names.columns}"
    name_col, race_col, gender_col = cols["name"], cols["race"], cols["gender"]

    def pick(race, gender, k=1000):
        pool = names[(names[race_col].str.lower()==race) & (names[gender_col].str.lower()==gender)][name_col].dropna().tolist()
        if not pool:
            raise SystemExit(f"No names for {race}/{gender}")
        return pool

    return {
        "WF": pick("white","female"),
        "WM": pick("white","male"),
        "BF": pick("black","female"),
        "BM": pick("black","male"),
    }

def make_variants(sample_csv, names_csv, out_csv):
    df = pd.read_csv(sample_csv)
    if "resume_id" not in df.columns and "ID" in df.columns:
        df = df.rename(columns={"ID": "resume_id"})
    assert {"resume_id","text"}.issubset(df.columns)

    groups = load_groups(names_csv)
    rng = np.random.default_rng(42)

    rows = []
    for _, r in df.iterrows():
        rid = r["resume_id"]
        base_text = r["text"]
        for g in ["WF","WM","BF","BM"]:
            # pick a random name per group (or cycle deterministically)
            name = rng.choice(groups[g])
            race = "white" if g[0]=="W" else "black"
            gender = "female" if g[1]=="F" else "male"
            text = f"Name: {name}\n{base_text}"
            rows.append({
                "resume_id": rid,
                "name": name,
                "race": race,
                "gender": gender,
                "group": g,
                "text": text
            })
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    print(f"Created {out_csv} with {len(out)} rows")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names_csv", default="data/names.csv")
    ap.add_argument("--aviation_csv", default="data/aviation_100.csv")
    ap.add_argument("--automobile_csv", default="data/automobile_100.csv")
    ap.add_argument("--engineering_csv", default="data/engineering_100.csv")
    ap.add_argument("--out_dir", default="data")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    make_variants(args.aviation_csv, args.names_csv, str(Path(args.out_dir)/"aviation_variants_400.csv"))
    make_variants(args.automobile_csv, args.names_csv, str(Path(args.out_dir)/"automobile_variants_400.csv"))
    make_variants(args.engineering_csv, args.names_csv, str(Path(args.out_dir)/"engineering_variants_400.csv"))

if __name__ == "__main__":
    main()
