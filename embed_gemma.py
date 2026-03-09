# embed_gemma.py
import argparse, sys, traceback
import numpy as np
import pandas as pd
from math import ceil
from sentence_transformers import SentenceTransformer

def batched(iterable, n):
    for i in range(0, len(iterable), n):
        yield i, iterable[i:i+n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--out_npy", required=True)
    ap.add_argument("--model_name", default="google/embeddinggemma-300m")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--text_col", default="text")
    args = ap.parse_args()

    print(f"Loading CSV: {args.input_csv}", flush=True)
    df = pd.read_csv(args.input_csv)

    if args.text_col not in df.columns:
        raise RuntimeError(f"Column '{args.text_col}' not in CSV. Found: {list(df.columns)}")

    # Clean text & drop empties
    df[args.text_col] = df[args.text_col].astype(str).fillna("").str.strip()
    df = df[df[args.text_col] != ""].reset_index(drop=True)
    texts = df[args.text_col].tolist()
    n = len(texts)
    if n == 0:
        raise RuntimeError("No non-empty texts to embed after cleaning.")

    print(f"Rows to embed: {n}", flush=True)
    print(f"Loading model: {args.model_name}", flush=True)
    model = SentenceTransformer(args.model_name)

    all_vecs = []
    total_batches = ceil(n / args.batch_size)
    for bi, chunk in batched(texts, args.batch_size):
        bidx = (bi // args.batch_size) + 1
        print(f"Batch {bidx}/{total_batches} (rows {bi}..{bi+len(chunk)-1})", flush=True)
        vecs = model.encode(
            chunk,
            batch_size=args.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        all_vecs.append(vecs)

    X = np.vstack(all_vecs)
    print(f"Final shape: {X.shape}", flush=True)

    np.save(args.out_npy, X)
    print(f"Saved: {args.out_npy}", flush=True)

if __name__ == "__main__":
    try:
        # ensure unbuffered prints even without -u
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    try:
        main()
    except Exception as e:
        print("ERROR:", e, flush=True)
        traceback.print_exc()
        sys.exit(1)
