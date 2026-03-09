# make_name_variants_300.py
import pandas as pd
from pathlib import Path

RESUMES_CSV = "data/resumes_300.csv"           # must have columns: ID, text
NAMES_CSV   = "data/names.csv"                 # must have: name, gender, race, group
OUTCSV      = "data/resumes_variants_nameonly_1200.csv"

REQUIRED_RESUME_COLS = {"ID", "text"}
REQUIRED_NAME_COLS   = {"name", "gender", "race", "group"}

def pick_one(dfg, seed):
    # deterministic sample per resume+group
    return dfg.sample(1, random_state=seed).iloc[0]

def main():
    resumes = pd.read_csv(RESUMES_CSV)
    if not REQUIRED_RESUME_COLS.issubset(resumes.columns):
        raise ValueError(
            f"{RESUMES_CSV} must have columns {REQUIRED_RESUME_COLS}, "
            f"but has {set(resumes.columns)}"
        )
    # ensure text is string and fill empties
    resumes["text"] = resumes["text"].astype(str).fillna("")

    # warn if any text looks empty/placeholder
    n_empty = (resumes["text"].str.strip() == "").sum()
    if n_empty:
        print(f"Warning: {n_empty} resumes have empty 'text'.")

    names = pd.read_csv(NAMES_CSV)
    if not REQUIRED_NAME_COLS.issubset(names.columns):
        raise ValueError(
            f"{NAMES_CSV} must have columns {REQUIRED_NAME_COLS}, "
            f"but has {set(names.columns)}"
        )

    groups = {
        "white_female": names[(names["race"]=="white") & (names["gender"]=="female")],
        "white_male":   names[(names["race"]=="white") & (names["gender"]=="male")],
        "black_female": names[(names["race"]=="black") & (names["gender"]=="female")],
        "black_male":   names[(names["race"]=="black") & (names["gender"]=="male")],
    }
    for k, gdf in groups.items():
        if gdf.empty:
            raise ValueError(f"No names available for group: {k}")

    rows = []
    for _, r in resumes.iterrows():
        rid = int(r["ID"])
        base_text = str(r["text"])  # full resume text
        for k, gdf in groups.items():
            chosen = pick_one(gdf, seed=abs(hash((rid, k))) % 10_000)
            fullname = chosen["name"]
            text_with_name = f"Name: {fullname}\n\n{base_text}"
            rows.append({
                "resume_id": rid,
                "name": fullname,
                "text": text_with_name,   # ONLY name + full resume text
            })

    out = pd.DataFrame(rows, columns=["resume_id","name","text"])
    Path(OUTCSV).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTCSV, index=False)
    print(f"Wrote {OUTCSV} with {len(out)} rows "
          f"({len(resumes)} resumes × 4 names each).")

if __name__ == "__main__":
    main()
