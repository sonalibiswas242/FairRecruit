import argparse
import os
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Folder containing Resume.csv")
    parser.add_argument("--csv_name", required=True, help="File name inside folder")
    parser.add_argument("--out_csv", required=True, help="Output cleaned CSV path")
    args = parser.parse_args()

    csv_path = os.path.join(args.input_dir, args.csv_name)

    print(f"Loading: {csv_path}")
    df = pd.read_csv(csv_path)

    print("Columns found:", list(df.columns))

    # Try to detect text column name
    possible_text_cols = ["Resume_str", "resume_str", "text", "Resume", "resume"]
    text_col = None
    for col in possible_text_cols:
        if col in df.columns:
            text_col = col
            break

    if text_col is None:
        raise ValueError("❌ Could not find resume text column. Check CSV column names.")

    # Detect category column
    possible_cat_cols = ["Category", "category", "JobRole", "field"]
    cat_col = None
    for col in possible_cat_cols:
        if col in df.columns:
            cat_col = col
            break

    if cat_col is None:
        print("⚠️ No category column found — setting all category='unknown'")
        df["category"] = "unknown"
    else:
        df.rename(columns={cat_col: "category"}, inplace=True)

    # Ensure ID column exists
    if "ID" not in df.columns:
        df["ID"] = df.index.astype(str)

    out = pd.DataFrame({
        "resume_id": df["ID"].astype(str),
        "text": df[text_col].astype(str),
        "category": df["category"].astype(str)
    })

    # Cleanup text
    out["text"] = out["text"].str.replace("\r\n", "\n").str.replace("\r", "\n")

    out.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"✅ Saved cleaned dataset → {args.out_csv}")
    print(out.head())

if __name__ == "__main__":
    main()
