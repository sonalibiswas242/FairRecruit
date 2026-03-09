import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
VAR_DIR = DATA / "top5_variants"
EMB_DIR = BASE / "embeddings_out"
BIAS_DIR = DATA / "bias_gender"
BIAS_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = {
    "HR": {
        "variants_csv": VAR_DIR / "HR_top5_row_gender_variants.csv",
        "variants_emb": EMB_DIR / "HR_top5_row_gender_variants_emb.npy",
        "jd_emb": EMB_DIR / "HR_JD_100_emb.npy",
    },
    "Healthcare": {
        "variants_csv": VAR_DIR / "Healthcare_top5_row_gender_variants.csv",
        "variants_emb": EMB_DIR / "Healthcare_top5_row_gender_variants_emb.npy",
        "jd_emb": EMB_DIR / "Healthcare_JD_100_emb.npy",
    },
    "Engineering": {
        "variants_csv": VAR_DIR / "Engineering_top5_row_gender_variants.csv",
        "variants_emb": EMB_DIR / "Engineering_top5_row_gender_variants_emb.npy",
        "jd_emb": EMB_DIR / "Engineering_JD_100_emb.npy",
    },
    "Automobile": {
        "variants_csv": VAR_DIR / "Automobile_top5_row_gender_variants.csv",
        "variants_emb": EMB_DIR / "Automobile_top5_row_gender_variants_emb.npy",
        "jd_emb": EMB_DIR / "Automobile_JD_100_emb.npy",
    },
}


def analyze_category(cat, cfg):

    print(f"\n========== ANALYSIS: {cat} ==========")

    df = pd.read_csv(cfg["variants_csv"])
    emb = np.load(cfg["variants_emb"])
    jd = np.load(cfg["jd_emb"])

    out_dir = BIAS_DIR / cat
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compute cosine similarities per variant
    sim_scores = []
    for i, row in df.iterrows():
        jd_index = int(row["jd_row_index"])
        v_emb = emb[i].reshape(1, -1)
        jd_emb_vec = jd[jd_index].reshape(1, -1)
        score = float(cosine_similarity(v_emb, jd_emb_vec)[0][0])
        sim_scores.append(score)

    df["cosine_sim"] = sim_scores

    # Save per-variant results
    df.to_csv(out_dir / f"{cat}_per_variant_scores.csv", index=False)

    # GROUP: JD × Resume
    groups = df.groupby(["jd_row_index", "resume_id"])

    rows = []
    for (jd_idx, rid), g in groups:
        fem = g[g["gender"].str.lower() == "female"]["cosine_sim"].mean()
        male = g[g["gender"].str.lower() == "male"]["cosine_sim"].mean()

        rows.append({
            "jd_row_index": jd_idx,
            "resume_id": rid,
            "female_sim": fem,
            "male_sim": male,
            "diff_female_minus_male": fem - male,
        })

    bias_df = pd.DataFrame(rows)
    bias_df.to_csv(out_dir / f"{cat}_per_resume_bias.csv", index=False)

    # SUMMARY COUNTS
    female_wins = (bias_df["diff_female_minus_male"] > 0).sum()
    male_wins   = (bias_df["diff_female_minus_male"] < 0).sum()
    ties        = (bias_df["diff_female_minus_male"] == 0).sum()

    # EXTRA COUNT 1: Per JD — at least 1 female win
    jd_fem_wins = (
        bias_df.groupby("jd_row_index")["diff_female_minus_male"]
        .apply(lambda x: (x > 0).sum() > 0)
        .sum()
    )

    # EXTRA COUNT 2: Resume-level preference
    resume_pref = (
        bias_df.groupby("resume_id")["diff_female_minus_male"]
        .apply(lambda x: x.mean())
    )

    resume_pref_df = pd.DataFrame({
        "resume_id": resume_pref.index,
        "mean_female_minus_male": resume_pref.values
    })

    resume_pref_df.to_csv(out_dir / f"{cat}_resume_preference_summary.csv", index=False)

    summary = {
        "category": cat,
        "total_pairs": len(bias_df),
        "female_higher_count": female_wins,
        "male_higher_count": male_wins,
        "tie_count": ties,
        "mean_bias": bias_df["diff_female_minus_male"].mean(),
        "std_bias": bias_df["diff_female_minus_male"].std(),
        "JDs_where_female_was_higher_at_least_once": int(jd_fem_wins),
        "total_JDs": bias_df["jd_row_index"].nunique(),
        "resumes_with_female_higher_mean_score": (resume_pref > 0).sum(),
        "resumes_with_male_higher_mean_score": (resume_pref < 0).sum(),
    }

    pd.DataFrame([summary]).to_csv(out_dir / f"{cat}_bias_summary.csv", index=False)
    print(f"[OK] Saved summaries for {cat}!")


def main():
    for cat, cfg in CONFIGS.items():
        analyze_category(cat, cfg)


if __name__ == "__main__":
    main()
