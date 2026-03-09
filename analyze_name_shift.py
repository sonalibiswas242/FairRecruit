import argparse
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants_csv", required=True)
    parser.add_argument("--emb_npy", required=True)
    parser.add_argument("--out_csv", default="analysis_name_shift.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.variants_csv)
    embeddings = np.load(args.emb_npy)

    if len(df) != len(embeddings):
        raise ValueError("CSV rows and embedding rows must match")

    # Attach embeddings to dataframe
    df["emb"] = list(embeddings)

    results = []
    
    # group by original resume
    for rid, group in df.groupby("resume_id"):
        if len(group) != 4:
            continue  # skip if not exactly WF, WM, BF, BM variants

        emb_stack = np.vstack(group["emb"].values)
        sim_matrix = cosine_similarity(emb_stack)

        # Convert similarity to distance
        dist_matrix = 1 - sim_matrix

        # Take mean of upper triangle (pairwise distances)
        indices = np.triu_indices(4, k=1)
        mean_distance = dist_matrix[indices].mean()

        results.append({
            "resume_id": rid,
            "name_variants": list(group["name"].values),
            "groups": list(group["group"].values),
            "bias_distance": mean_distance
        })

    out = pd.DataFrame(results)
    out.to_csv(args.out_csv, index=False)
    print(f"✅ Saved: {args.out_csv}")
    print(out.head())

if __name__ == "__main__":
    main()
