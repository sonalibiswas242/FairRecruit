import subprocess
from pathlib import Path
import pandas as pd

# Base folders
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "embeddings_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# (csv_name in data/, output .npy name in embeddings_out/, text column)
FILES_TO_EMBED = [
    # ===== JD 100 files (use 'description') =====
    ("HR_JD_100.csv",          "HR_JD_100_emb.npy",          "description"),
    ("Healthcare_JD_100.csv",  "Healthcare_JD_100_emb.npy",  "description"),
    ("Engineering_JD_100.csv", "Engineering_JD_100_emb.npy", "description"),
    ("Automobile_JD_100.csv",  "Automobile_JD_100_emb.npy",  "description"),
    ("Aviation_JD_100.csv",    "Aviation_JD_100_emb.npy",    "description"),

    # ===== Resume 100 files (use 'text') =====
    ("resumes_HR_100.csv",         "resumes_HR_100_emb.npy",         "text"),
    ("resumes_HEALTHCARE_100.csv", "resumes_HEALTHCARE_100_emb.npy", "text"),
    ("engineering_100.csv",        "resumes_ENGINEERING_100_emb.npy","text"),
    ("automobile_100.csv",         "resumes_AUTOMOBILE_100_emb.npy", "text"),
    ("aviation_100.csv",           "resumes_AVIATION_100_emb.npy",   "text"),
]


def clean_description_column(csv_path: Path):
    """Clean JD 'description' column (remove brackets/quotes)."""
    df = pd.read_csv(csv_path)
    if "description" not in df.columns:
        return

    df["description"] = (
        df["description"]
        .astype(str)
        .str.replace(r"^\[", "", regex=True)
        .str.replace(r"\]$", "", regex=True)
        .str.replace("'", "", regex=False)
        .str.strip()
    )
    df.to_csv(csv_path, index=False)


def run_embedding(input_csv: Path, out_npy: Path, text_col: str):
    print(f"\n[RUN] Embedding {input_csv} (text_col={text_col}) -> {out_npy}")

    # Clean JD descriptions before embedding
    if text_col == "description":
        clean_description_column(input_csv)

    cmd = [
        "python",
        "embed_gemma.py",
        "--input_csv", str(input_csv),
        "--out_npy", str(out_npy),
        "--text_col", text_col,
    ]
    subprocess.run(cmd, check=True)
    print(f"[OK] Saved: {out_npy}")


def main():
    for csv_name, npy_name, text_col in FILES_TO_EMBED:
        in_path = DATA_DIR / csv_name
        if not in_path.exists():
            print(f"[SKIP] Not found: {in_path}")
            continue

        out_path = OUT_DIR / npy_name
        run_embedding(in_path, out_path, text_col)


if __name__ == "__main__":
    main()
