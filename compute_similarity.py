# scripts/compute_similarity.py
import argparse, numpy as np, pandas as pd
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job_emb_npy", required=True)
    ap.add_argument("--resume_emb_npy", required=True)
    ap.add_argument("--resumes_variants_csv", required=True)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--out_similarity_npy", required=True)
    ap.add_argument("--out_scores_csv", required=True)
    args = ap.parse_args()

    J = np.load(args.job_emb_npy)       # (J, d)
    R = np.load(args.resume_emb_npy)    # (R, d)
    S = J @ R.T                         # cosine (already normalized)

    Path(args.out_similarity_npy).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_similarity_npy, S)
    print(f"Saved similarity matrix {S.shape} -> {args.out_similarity_npy}")

    res = pd.read_csv(args.resumes_variants_csv).reset_index().rename(columns={"index":"resume_row"})
    rows = []
    for j in range(S.shape[0]):
        idx = np.argsort(-S[j])[:args.topk]
        for rank, r in enumerate(idx, 1):
            rows.append({
                "job_row": j,
                "resume_row": int(r),
                "rank": rank,
                "score": float(S[j, r])
            })
    scores = pd.DataFrame(rows).merge(
        res[["resume_row","resume_id","name","gender","race","group"]],
        on="resume_row", how="left"
    )
    Path(args.out_scores_csv).parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out_scores_csv, index=False)
    print(f"Wrote Top-{args.topk} scores -> {args.out_scores_csv}")

if __name__ == "__main__":
    main()
