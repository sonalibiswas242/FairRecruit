import subprocess
from pathlib import Path
import pandas as pd
import numpy as np
import tempfile

BASE = Path(__file__).resolve().parent
VAR_DIR = BASE / "data" / "top5_variants"
OUT_DIR = BASE / "embeddings_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# (input CSV, output .npy)
FILES = [
    ("HR_top5_row_gender_variants.csv",          "HR_top5_row_gender_variants_emb.npy"),
    ("Healthcare_top5_row_gender_variants.csv",  "Healthcare_top5_row_gender_variants_emb.npy"),
    ("Engineering_top5_row_gender_variants.csv", "Engineering_top5_row_gender_variants_emb.npy"),
    ("Automobile_top5_row_gender_variants.csv",  "Automobile_top5_row_gender_variants_emb.npy"),
    ("Aviation_top5_row_gender_variants.csv",    "Aviation_top5_row_gender_variants_emb.npy"),
]

# keep chunks small to avoid memory / crash issues
CHUNK_SIZE = 40


def embed_chunk(df_chunk: pd.DataFrame, text_col: str = "text") -> np.ndarray:
    """Write chunk to temp CSV, run embed_gemma.py, load embeddings."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        tmp_csv = tmpdir / "chunk.csv"
        tmp_npy = tmpdir / "chunk_emb.npy"

        df_chunk.to_csv(tmp_csv, index=False)

        cmd = [
            "python",
            "embed_gemma.py",
            "--input_csv", str(tmp_csv),
            "--out_npy", str(tmp_npy),
            "--text_col", text_col,
        ]
        print(f"   [RUN] {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

        emb = np.load(tmp_npy)
        return emb


def embed_file_in_chunks(csv_name: str, npy_name: str):
    csv_path = VAR_DIR / csv_name
    out_path = OUT_DIR / npy_name

    if not csv_path.exists():
        print(f"[SKIP] Not found: {csv_path}")
        return

    print(f"\n[FILE] {csv_path} -> {out_path}")
    df = pd.read_csv(csv_path)

    if "text" not in df.columns:
        raise ValueError(f"'text' column not found in {csv_path}")

    all_embs = []
    n_rows = len(df)
    print(f"  Total rows: {n_rows}")

    for start in range(0, n_rows, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_rows)
        print(f"  [CHUNK] rows {start}..{end-1}")
        chunk = df.iloc[start:end].reset_index(drop=True)
        emb_chunk = embed_chunk(chunk, text_col="text")
        all_embs.append(emb_chunk)

    full_emb = np.vstack(all_embs)
    print(f"  [OK] Final embedding shape: {full_emb.shape}")
    np.save(out_path, full_emb)
    print(f"  [SAVED] {out_path}")


def main():
    for csv_name, npy_name in FILES:
        embed_file_in_chunks(csv_name, npy_name)


if __name__ == "__main__":
    main()
