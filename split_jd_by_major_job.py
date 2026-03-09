import pandas as pd
from pathlib import Path

# Correct path to your CSV
INPUT_PATH = Path("data/JD_data.csv")

# Output folder
OUTPUT_DIR = Path("data/jd_excels")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load CSV
df = pd.read_csv(INPUT_PATH)

print("Loaded rows:", len(df))
print("Columns:", df.columns.tolist())

# Mapping each major_job to its category
CATEGORY_MAP = {
    "HR": [
        "BUSINESS AND ADMINISTRATION ASSOCIATE PROFESSIONALS",
        "ADMINISTRATIVE AND COMMERCIAL MANAGERS",
    ],
    "Healthcare": [
        "HEALTH ASSOCIATE PROFESSIONALS",
        "HEALTH PROFESSIONALS",
    ],
    "Engineering": [
        "SCIENCE AND ENGINEERING PROFESSIONALS",
    ],
    "Automobile": [
        "DRIVERS AND MOBILE PLANT OPERATORS",
    ],
    "Aviation": [
        "PROTECTIVE SERVICES WORKERS",
    ],
}

# Split into category files
for category_name, major_jobs in CATEGORY_MAP.items():
    sub_df = df[df["major_job"].isin(major_jobs)].copy()

    if sub_df.empty:
        print(f"[WARN] No rows found for {category_name}")
        continue

    out_path = OUTPUT_DIR / f"{category_name}_JD_data.csv"
    sub_df.to_csv(out_path, index=False)

    print(f"[OK] Saved {len(sub_df)} rows for {category_name}: {out_path}")
