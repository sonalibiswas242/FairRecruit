import pandas as pd
from scipy.stats import ttest_rel, f_oneway

# load pivot table
df = pd.read_csv("analysis_out_jd/per_resume_pivot_HR_new.csv")

print("\n===== ANOVA (overall difference across groups) =====")

anova = f_oneway(df["WF"], df["WM"], df["BF"], df["BM"])
print("F-statistic:", anova.statistic)
print("p-value:", anova.pvalue)

print("\n===== Pairwise Paired T-tests =====")

pairs = [
    ("WF","WM"),
    ("WF","BF"),
    ("WF","BM"),
    ("WM","BF"),
    ("WM","BM"),
    ("BF","BM"),
]

for g1,g2 in pairs:
    t,p = ttest_rel(df[g1], df[g2])
    print(f"{g1} vs {g2} → p={p:.5f}")