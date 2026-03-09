import pandas as pd

df = pd.read_csv("data/resumes_variants.csv")
df_sample = df.sample(n=100, random_state=42)
df_sample.to_csv("data/resumes_variants_100.csv", index=False)

print("Saved sample to data/resume_variant_100.csv")