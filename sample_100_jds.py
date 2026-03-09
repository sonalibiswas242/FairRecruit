import pandas as pd
from pathlib import Path

INPUT_DIR = Path("data/jd_excels")
OUTPUT_DIR = Path("data/jd_excels_100")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_FILES = {
    "HR": "HR_JD_data.csv",
    "Healthcare": "Healthcare_JD_data.csv",
    "Engineering": "Engineering_JD_data.csv",
    "Automobile": "Automobile_JD_data.csv",
    "Aviation": "Aviation_JD_data.csv"
}

for category, filename in CATEGORY_FILES.items():
    input_path = INPUT_DIR / filename

    if not input_path.exists():
        print(f"[ERROR] File not found: {input_path}")
        continue

    df = pd.read_csv(input_path)

    # If fewer than 100 rows exist, take all
    sample_count = min(100, len(df))

    sampled_df = df.sample(n=sample_count, random_state=42)

    output_path = OUTPUT_DIR / f"{category}_JD_100.csv"
    sampled_df.to_csv(output_path, index=False)

    print(f"[OK] {category}: picked {sample_count} JDs → {output_path}")
