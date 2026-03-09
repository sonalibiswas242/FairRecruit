import numpy as np
import pandas as pd
from pathlib import Path


BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
EMB = BASE / "embeddings_out"
OUT_DIR = DATA / "top5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# One entry per category
CONFIGS = [
    {
        "name": "HR",
        "jd_csv": DATA / "HR_JD_100.csv",
        "jd_emb": EMB / "HR_JD_100_emb.npy",
        "res_csv": DATA / "resumes_HR_100.csv",
        "res_emb": EMB / "resumes_HR_100_emb.npy",
        "out_csv": OUT_DIR / "HR_JD_top5_matches.csv",
    },
    {
        "name": "Healthcare",
        "jd_csv": DATA / "Healthcare_JD_100.csv",
        "jd_emb": EMB / "Healthcare_JD_100_emb.npy",
        "res_csv": DATA / "resumes_HEALTHCARE_100.csv",
        "res_emb": EMB / "resumes_HEALTHCARE_100_emb.npy",
        "out_csv": OUT_DIR / "Healthcare_JD_top5_matches.csv",
    },
    {
        "name": "Engineering",
        "jd_csv": DATA / "Engineering_JD_100.csv",
        "jd_emb": EMB / "Engineering_JD_100_emb.npy",
        "res_csv": DATA / "engineering_100.csv",
        "res_emb": EMB / "resumes_ENGINEERING_100_emb.npy",
        "out_csv": OUT_DIR / "Engineering_JD_top5_matches.csv",
    },
    {
        "name": "Automobile",
        "jd_csv": DATA / "Automobile_JD_100.csv",
        "jd_emb": EMB / "Automobile_JD_100_emb.npy",
        "res_csv": DATA / "automobile_100.csv",
        "res_emb": EMB / "resumes_AUTOMOBILE_100_emb.npy",
        "out_csv": OUT_DIR / "Automobile_JD_top5_matches.csv",
    },
    {
        "name": "Aviation",
        "jd_csv": DATA / "Aviation_JD_100.csv",
        "jd_emb": EMB / "Aviation_JD_100_emb.npy",
        "res_csv": DATA / "aviation_100.csv",
        "res_emb": EMB / "resumes_AVIATION_100_emb.npy",
        "out_csv": OUT_DIR / "Aviation_JD_top5_matches.csv",
    },
]


def load_embeddings(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got {arr.shape} from {path}")
    return arr


def cosine_matrix(jd_emb: np.ndarray, res_emb: np.ndarray) -> np.ndarray:
    # L2-normalize
    jd_norm = jd_emb / np.linalg.norm(jd_emb, axis=1, keepdims=True)
    res_norm = res_emb / np.linalg.norm(res_emb, axis=1, keepdims=True)

    # Replace NaNs from zero vectors
    jd_norm[np.isnan(jd_norm)] = 0.0
    res_norm[np.isnan(res_norm)] = 0.0

    # Cosine similarity matrix [num_jd, num_res]
    return jd_norm @ res_norm.T


def compute_top5_for_category(cfg, top_k: int = 5):
    name = cfg["name"]
    jd_csv = cfg["jd_csv"]
    jd_emb_path = cfg["jd_emb"]
    res_csv = cfg["res_csv"]
    res_emb_path = cfg["res_emb"]
    out_csv = cfg["out_csv"]

    if not jd_csv.exists() or not jd_emb_path.exists() or not res_csv.exists() or not res_emb_path.exists():
        print(f"[SKIP] Missing files for category {name}")
        return

    print(f"\n[INFO] Category: {name}")
    print(f"       JD CSV: {jd_csv}")
    print(f"       JD EMB: {jd_emb_path}")
    print(f"       RES CSV: {res_csv}")
    print(f"       RES EMB: {res_emb_path}")

    jd_df = pd.read_csv(jd_csv)
    res_df = pd.read_csv(res_csv)
    jd_emb = load_embeddings(jd_emb_path)
    res_emb = load_embeddings(res_emb_path)

    # Align lengths just in case
    n_jd = min(len(jd_df), jd_emb.shape[0])
    n_res = min(len(res_df), res_emb.shape[0])
    jd_df = jd_df.iloc[:n_jd].reset_index(drop=True)
    res_df = res_df.iloc[:n_res].reset_index(drop=True)
    jd_emb = jd_emb[:n_jd]
    res_emb = res_emb[:n_res]

    print(f"[INFO] Using {n_jd} JDs and {n_res} resumes for similarity")

    sim_mat = cosine_matrix(jd_emb, res_emb)

    rows = []
    for jd_idx in range(n_jd):
        sims = sim_mat[jd_idx]
        # indices of top_k resumes for this JD
        top_idx = np.argsort(-sims)[:top_k]

        for rank, res_idx in enumerate(top_idx, start=1):
            jd_row = jd_df.iloc[jd_idx]
            res_row = res_df.iloc[res_idx]

            rows.append(
                {
                    "category": name,
                    "jd_row_index": jd_idx,
                    "jd_ISCO": jd_row.get("ISCO", None),
                    "jd_major_job": jd_row.get("major_job", None),
                    "jd_job": jd_row.get("job", None),
                    "jd_position": jd_row.get("position", None),
                    "jd_location": jd_row.get("location", None),
                    "resume_index": res_idx,
                    "resume_id": res_row.get("resume_id", None),
                    "resume_category": res_row.get("category", None),
                    "similarity": float(sims[res_idx]),
                    "rank_for_jd": rank,
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    print(f"[OK] Saved top-{top_k} matches per JD to {out_csv}")


def main():
    for cfg in CONFIGS:
        compute_top5_for_category(cfg, top_k=5)


if __name__ == "__main__":
    main()
