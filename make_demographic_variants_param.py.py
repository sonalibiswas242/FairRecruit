import argparse
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume_csv", required=True, help="Path to resumes CSV")
    ap.add_argument("--names_csv", required=True, help="Path to names CSV")
    ap.add_argument("--out_csv", required=True, help="Where to save output")
    ap.add_argument("--n_resumes", type=int, default=100, help="How many resumes to use")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Load data
    resumes = pd.read_csv(args.resume_csv)
    names = pd.read_csv(args.names_csv)

    # Detect resume text column
    possible_text_cols = ["text", "Resume", "Resume_str", "resume_text", "Cleaned_Text"]
    for c in possible_text_cols:
        if c in resumes.columns:
            text_col = c
            break
    else:
        raise ValueError("No resume text column found.")

    # Detect resume id column
    for c in ["ID", "id", "resume_id"]:
        if c in resumes.columns:
            id_col = c
            break
    else:
        raise ValueError("No resume ID column found.")

    resumes = resumes[[id_col, text_col]].dropna().copy()
    resumes = resumes.sample(n=args.n_resumes, random_state=args.seed)

    # Select exactly 1 name per group
    def pick_one(race, gender):
        return names[(names.race == race) & (names.gender == gender)].name.sample(1, random_state=args.seed).iloc[0]

    representatives = {
        "WF": pick_one("white", "female"),
        "WM": pick_one("white", "male"),
        "BF": pick_one("black", "female"),
        "BM": pick_one("black", "male"),
    }

    rows = []
    for _, r in resumes.iterrows():
        rid, base_text = r[id_col], r[text_col]
        for group, name in representatives.items():
            race = "white" if group.startswith("W") else "black"
            gender = "female" if group.endswith("F") else "male"
            rows.append({
                "resume_id": rid,
                "name": name,
                "race": race,
                "gender": gender,
                "group": group,
                "text": f"Name: {name}\n{base_text}"
            })

    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False)
    print("✅ Created:", args.out_csv)
    print(out.groupby("group").size())

if __name__ == "__main__":
    main()
