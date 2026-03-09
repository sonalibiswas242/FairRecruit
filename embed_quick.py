import argparse, sys, os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--out_npy", required=True)
    ap.add_argument("--text_col", default="text")
    ap.add_argument("--model_name", default="google/embeddinggemma-300m")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    texts = df[args.text_col].astype(str).tolist()
    n = len(texts)
    print(f"Rows to embed: {n}")

    model = SentenceTransformer(args.model_name)
    embeds = []
    bs = args.batch_size

    for i in tqdm(range(0, n, bs), desc="Embedding", unit="batch"):
        chunk = texts[i:i+bs]
        vecs = model.encode(
            chunk,
            batch_size=min(bs, len(chunk)),
            show_progress_bar=False,
            normalize_embeddings=False,
            convert_to_numpy=True
        )
        embeds.append(vecs)
        print(f"  ✓ batch {i//bs+1}/{(n+bs-1)//bs}  rows {i}..{i+len(chunk)-1}", flush=True)

    X = np.vstack(embeds)
    print(f"Final shape: {X.shape}  dtype: {X.dtype}")
    if X.shape[0] != n:
        raise RuntimeError(f"Mismatch: embedded {X.shape[0]} != csv rows {n}")

    os.makedirs(os.path.dirname(args.out_npy) or ".", exist_ok=True)
    np.save(args.out_npy, X)
    print(f"Saved -> {args.out_npy}")

if __name__ == "__main__":
    main()
