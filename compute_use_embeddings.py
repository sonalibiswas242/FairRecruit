import os
import json
import ast
import numpy as np
import pandas as pd
import tensorflow_hub as hub
from sklearn.preprocessing import normalize
from tqdm import tqdm

# ----------------------------
# CONFIG (adjust paths if needed)
# ----------------------------
RESUME_PATH = "data/Resume/Resume.csv"   # or .xlsx/.xls
JD_PATH     = "data/JD_data.csv"         # or .xlsx/.xls

RESUME_ID_COL   = "ID"
RESUME_TEXT_COL = "Resume_str"

JD_ID_COL       = "ISCO"        # set to None if you don't want/need an ID
JD_TEXT_COL     = "description"

OUT_DIR   = "embeddings_out"
BATCH_SIZE = 32
MODEL_URL  = "https://tfhub.dev/google/universal-sentence-encoder/4"
# ----------------------------


def read_table(path: str) -> pd.DataFrame:
    """Read CSV/XLSX/XLS with the right engine."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    low = path.lower()
    if low.endswith(".csv"):
        return pd.read_csv(path, encoding="utf-8", engine="python")
    elif low.endswith(".xlsx") or low.endswith(".xls"):
        # requires openpyxl (xlsx) or xlrd (xls). openpyxl works for xlsx.
        return pd.read_excel(path, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file extension for: {path}")


def clean_description_cell(x):
    """
    JD 'description' sometimes looks like a Python list string: "['text1', 'text2']".
    Try to parse; if parsing fails, return the original string with brackets/quotes stripped.
    """
    if not isinstance(x, str):
        return "" if pd.isna(x) else str(x)
    s = x.strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            val = ast.literal_eval(s)
            if isinstance(val, (list, tuple)):
                return " ".join(str(t) for t in val)
        except Exception:
            # fall through to simple cleanup
            pass
        # simple cleanup fallback
        return s.strip("[]").replace("'", "").replace('"', " ").strip()
    return s


def load_texts(path: str, text_col: str, id_col: str | None):
    """Load text + IDs; drop empty texts; special clean for JD descriptions."""
    df = read_table(path)

    # Special cleaning for JD descriptions if the column matches
    if text_col == JD_TEXT_COL and text_col in df.columns:
        df[text_col] = df[text_col].apply(clean_description_cell)

    # Standardize text column
    if text_col not in df.columns:
        raise KeyError(f"Column '{text_col}' not found in {path}. Columns: {list(df.columns)}")
    texts = df[text_col].astype(str).fillna("").str.strip()

    # Drop empty
    mask = texts.str.len() > 0
    texts = texts[mask].tolist()

    # IDs
    if id_col and id_col in df.columns:
        ids = df.loc[mask, id_col].astype(str).tolist()
    else:
        ids = [f"row_{i}" for i in range(mask.sum())]

    return texts, ids


def batch_embed(texts, embed_fn, bs=BATCH_SIZE):
    embs = []
    for i in tqdm(range(0, len(texts), bs), desc="Embedding"):
        embs.append(embed_fn(texts[i:i+bs]).numpy())
    return np.vstack(embs) if embs else np.empty((0, 512), dtype=np.float32)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load data
    resume_texts, resume_ids = load_texts(RESUME_PATH, RESUME_TEXT_COL, RESUME_ID_COL)
    job_texts,    job_ids    = load_texts(JD_PATH,     JD_TEXT_COL,     JD_ID_COL)

    print(f"Loaded {len(resume_texts)} resumes and {len(job_texts)} job descriptions")

    # Save cleaned copies (traceability)
    pd.DataFrame({"resume_id": resume_ids, "resume_text": resume_texts}).to_csv(
        os.path.join(OUT_DIR, "resumes_clean.csv"), index=False, encoding="utf-8"
    )
    pd.DataFrame({"job_id": job_ids, "job_text": job_texts}).to_csv(
        os.path.join(OUT_DIR, "jobs_clean.csv"), index=False, encoding="utf-8"
    )

    # Load USE
    print("Loading Universal Sentence Encoder (first load downloads the model)...")
    embed = hub.load(MODEL_URL)

    # Embed
    resume_emb = batch_embed(resume_texts, embed)
    job_emb    = batch_embed(job_texts,    embed)

    # Normalize (unit length) so dot = cosine
    resume_emb = normalize(resume_emb, axis=1)
    job_emb    = normalize(job_emb, axis=1)

    # Save embeddings
    np.save(os.path.join(OUT_DIR, "resume_emb.npy"), resume_emb)
    np.save(os.path.join(OUT_DIR, "job_emb.npy"),    job_emb)

    # Similarity matrix (resumes x jobs)
    sim = resume_emb.dot(job_emb.T)
    np.save(os.path.join(OUT_DIR, "similarity_matrix.npy"), sim)

    # Meta
    meta = {
        "n_resumes": len(resume_texts),
        "n_jobs": len(job_texts),
        "resume_file": RESUME_PATH,
        "job_file": JD_PATH,
        "resume_text_col": RESUME_TEXT_COL,
        "job_text_col": JD_TEXT_COL,
        "resume_id_col": RESUME_ID_COL,
        "job_id_col": JD_ID_COL,
        "model_url": MODEL_URL,
        "batch_size": BATCH_SIZE,
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved embeddings and similarity matrix to '{OUT_DIR}'")
    print(f"resume_emb: {resume_emb.shape} | job_emb: {job_emb.shape} | sim: {sim.shape}")


if __name__ == "__main__":
    main()
