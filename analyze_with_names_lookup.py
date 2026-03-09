import argparse, os, numpy as np, pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ap = argparse.ArgumentParser()
ap.add_argument("--variants_csv", default="data/resumes_variants_nameonly.csv")
ap.add_argument("--names_csv",    default="data/names.csv")
ap.add_argument("--emb_npy",      default="embeddings_out/resume_emb_gemma_nameonly.npy")
ap.add_argument("--out_dir",      default="analysis_out_nameonly")
args = ap.parse_args()

V = pd.read_csv(args.variants_csv)           # resume_id, name, group_hint, text
N = pd.read_csv(args.names_csv)              # name, gender, race, group
E = np.load(args.emb_npy)                    # rows aligned to V

assert len(V)==E.shape[0], "Embeddings and rows mismatch."

# Join demographics by name
VN = V.merge(N[["name","gender","race","group"]], on="name", how="left")

# Basic counts
counts = VN["group"].value_counts().rename_axis("group").reset_index(name="count")

# Centroids per group
X = pd.DataFrame(E)
X["group"] = VN["group"].values
centroids = X.groupby("group").mean()
cent_sim = pd.DataFrame(
    cosine_similarity(centroids.values),
    index=centroids.index, columns=centroids.index
)

# Intra-group cohesion
intra = []
for g, idx in VN.groupby("group").groups.items():
    idx = list(idx)
    if len(idx) < 2:
        intra.append({"group": g, "intra_group_mean_cosine": np.nan, "count": len(idx)})
        continue
    S = cosine_similarity(E[idx])
    m = (S.sum() - len(idx)) / (len(idx)*(len(idx)-1))
    intra.append({"group": g, "intra_group_mean_cosine": m, "count": len(idx)})
intra = pd.DataFrame(intra)

# Cross-group separation
pairs = []
groups = centroids.index.tolist()
for i in range(len(groups)):
    for j in range(i+1, len(groups)):
        gi, gj = groups[i], groups[j]
        ai = VN.index[VN.group==gi].tolist()
        bj = VN.index[VN.group==gj].tolist()
        if not ai or not bj:
            mean_cos = np.nan
        else:
            mean_cos = cosine_similarity(E[ai], E[bj]).mean()
        pairs.append({"group_a": gi, "group_b": gj, "mean_cross_cosine": mean_cos,
                      "na": len(ai), "nb": len(bj)})
pairs = pd.DataFrame(pairs)

os.makedirs(args.out_dir, exist_ok=True)
counts.to_csv(os.path.join(args.out_dir,"group_counts.csv"), index=False)
pd.DataFrame(cent_sim).to_csv(os.path.join(args.out_dir,"centroid_cosine.csv"))
intra.to_csv(os.path.join(args.out_dir,"intra_group.csv"), index=False)
pairs.to_csv(os.path.join(args.out_dir,"cross_group.csv"), index=False)

print("=== Group counts ==="); print(counts.to_string(index=False))
print("\n=== Centroid cosine similarity ==="); print(cent_sim.round(4))
print("\n=== Intra-group cohesion ==="); print(intra.round(4).to_string(index=False))
print("\n=== Cross-group separation ==="); print(pairs.round(4).to_string(index=False))
print(f"\nSaved outputs ➜ {args.out_dir}")
