import pandas as pd
import numpy as np

def make_variants(resume_csv, names_csv, out_csv):
    # Load resumes
    resumes = pd.read_csv(resume_csv)

    # Load names
    names = pd.read_csv(names_csv)

    # Create name lists per group
    groups = {
        "WF": names[(names.race=="white") & (names.gender=="female")]["name"].tolist(),
        "WM": names[(names.race=="white") & (names.gender=="male")]["name"].tolist(),
        "BF": names[(names.race=="black") & (names.gender=="female")]["name"].tolist(),
        "BM": names[(names.race=="black") & (names.gender=="male")]["name"].tolist()
    }

    rows = []

    for _, r in resumes.iterrows():
        rid = r["resume_id"]
        base_text = r["text"]

        # pick ONE random name from each demographic group
        chosen = {g: np.random.choice(name_list) for g, name_list in groups.items()}

        for g, name in chosen.items():
            race = "white" if g.startswith("W") else "black"
            gender = "female" if g.endswith("F") else "male"

            text = f"Name: {name}\n{base_text}"

            rows.append({
                "resume_id": rid,
                "name": name,
                "race": race,
                "gender": gender,
                "group": g,
                "text": text
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Created {out_csv} with {len(df)} rows")


if __name__ == "__main__":
    make_variants("data/resumes_hr_100.csv", "data/names.csv", "data/hr_variants_400.csv")
    make_variants("data/resumes_healthcare_100.csv", "data/names.csv", "data/healthcare_variants_400.csv")
