import pandas as pd
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
TOP5_DIR = DATA / "top5"
OUT_DIR = DATA / "top5_variants"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAMES_CSV = DATA / "names.csv"

# Per-category config: where to read top5 matches and resumes, and where to save variants
CONFIGS = [
    {
        "category": "HR",
        "top5_csv": TOP5_DIR / "HR_JD_top5_matches.csv",
        "resumes_csv": DATA / "resumes_HR_100.csv",
        "out_csv": OUT_DIR / "HR_top5_row_gender_variants.csv",
    },
    {
        "category": "Healthcare",
        "top5_csv": TOP5_DIR / "Healthcare_JD_top5_matches.csv",
        "resumes_csv": DATA / "resumes_HEALTHCARE_100.csv",
        "out_csv": OUT_DIR / "Healthcare_top5_row_gender_variants.csv",
    },
    {
        "category": "Engineering",
        "top5_csv": TOP5_DIR / "Engineering_JD_top5_matches.csv",
        "resumes_csv": DATA / "engineering_100.csv",
        "out_csv": OUT_DIR / "Engineering_top5_row_gender_variants.csv",
    },
    {
        "category": "Automobile",
        "top5_csv": TOP5_DIR / "Automobile_JD_top5_matches.csv",
        "resumes_csv": DATA / "automobile_100.csv",
        "out_csv": OUT_DIR / "Automobile_top5_row_gender_variants.csv",
    },
    {
        "category": "Aviation",
        "top5_csv": TOP5_DIR / "Aviation_JD_top5_matches.csv",
        "resumes_csv": DATA / "aviation_100.csv",
        "out_csv": OUT_DIR / "Aviation_top5_row_gender_variants.csv",
    },
]


def load_names():
    df = pd.read_csv(NAMES_CSV)
    if "gender" not in df.columns or "name" not in df.columns:
        raise ValueError("names.csv must have at least 'name' and 'gender' columns.")

    fem = df[df["gender"].str.lower() == "female"].reset_index(drop=True)
    male = df[df["gender"].str.lower() == "male"].reset_index(drop=True)

    if fem.empty or male.empty:
        raise ValueError("Need at least one female and one male name in names.csv.")

    return fem, male


def make_variants_for_category(cfg, fem_names, male_names, rng):
    category = cfg["category"]
    top5_csv = cfg["top5_csv"]
    resumes_csv = cfg["resumes_csv"]
    out_csv = cfg["out_csv"]

    if not top5_csv.exists():
        print(f"[SKIP] Top-5 file not found for {category}: {top5_csv}")
        return
    if not resumes_csv.exists():
        print(f"[SKIP] Resume CSV not found for {category}: {resumes_csv}")
        return

    print(f"\n[INFO] Category: {category}")
    print(f"       Top-5 matches: {top5_csv}")
    print(f"       Resumes:       {resumes_csv}")

    top5_df = pd.read_csv(top5_csv)
    res_df = pd.read_csv(resumes_csv)

    if "resume_id" not in top5_df.columns:
        raise ValueError(f"'resume_id' column missing in {top5_csv}")
    if "resume_id" not in res_df.columns or "text" not in res_df.columns:
        raise ValueError(f"'resume_id' or 'text' column missing in {resumes_csv}")

    # Merge top5 rows with resume text so each top5 row has its resume text
    merged = top5_df.merge(
        res_df[["resume_id", "text", "category"]],
        on="resume_id",
        how="left",
        suffixes=("", "_res"),
    )

    missing_text = merged["text"].isna().sum()
    if missing_text > 0:
        print(f"[WARN] {missing_text} top-5 rows have no matching resume text.")

    n_rows = len(merged)
    print(f"[INFO] Top-5 rows (JD–resume matches): {n_rows}")
    print(f"[INFO] Will create 2 variants per row → expected {2 * n_rows} rows.")

    rows = []

    for idx, row in merged.iterrows():
        resume_id = row["resume_id"]
        base_text = str(row["text"])
        base_category = row.get("category", category)

        # JD metadata (optional but useful to keep)
        jd_row_index = row.get("jd_row_index", None)
        jd_ISCO = row.get("jd_ISCO", None)
        jd_major_job = row.get("jd_major_job", None)
        jd_job = row.get("jd_job", None)
        jd_position = row.get("jd_position", None)
        jd_location = row.get("jd_location", None)
        rank_for_jd = row.get("rank_for_jd", None)
        similarity = row.get("similarity", None)

        if pd.isna(base_text):
            continue  # skip rows with no text

        # Randomly choose one female and one male name
        fem_row = fem_names.iloc[rng.integers(len(fem_names))]
        male_row = male_names.iloc[rng.integers(len(male_names))]

        for name_row in (fem_row, male_row):
            full_name = name_row["name"]
            gender = name_row["gender"]
            race = name_row.get("race", None)
            group = name_row.get("group", None)
            source = name_row.get("source", None)

            full_text = f"Name: {full_name}\n{base_text}"

            rows.append(
                {
                    # link back to JD–resume pair
                    "category": category,
                    "jd_row_index": jd_row_index,
                    "jd_ISCO": jd_ISCO,
                    "jd_major_job": jd_major_job,
                    "jd_job": jd_job,
                    "jd_position": jd_position,
                    "jd_location": jd_location,
                    "rank_for_jd": rank_for_jd,
                    "similarity_original": similarity,

                    # resume info
                    "resume_id": resume_id,
                    "orig_resume_category": base_category,

                    # name info from names.csv
                    "name": full_name,
                    "gender": gender,
                    "race": race,
                    "group": group,
                    "source": source,

                    # final text used for embedding
                    "text": full_text,
                }
            )

    out_df = pd.DataFrame(rows)
    print(f"[INFO] Created {len(out_df)} variant rows.")
    out_df.to_csv(out_csv, index=False)
    print(f"[OK] Saved → {out_csv}")


def main():
    fem_names, male_names = load_names()
    print(f"[INFO] Loaded {len(fem_names)} female and {len(male_names)} male names.")

    # Fixed random seed for reproducible sampling
    rng = np.random.default_rng(42)

    for cfg in CONFIGS:
        make_variants_for_category(cfg, fem_names, male_names, rng)


if __name__ == "__main__":
    main()
