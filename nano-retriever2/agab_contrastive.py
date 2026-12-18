import pandas as pd

df = pd.read_csv("data/preprocessing_data/agab_extracted.csv")

# patents + literature만
df = df[df["dataset"].isin(["patents", "literature"])]

# 항원당 나노바디 2개 이상인 항원만
counts = df.groupby("antigen_sequence")["heavy_sequence"].nunique()
valid = counts[counts >= 2].index
df = df[df["antigen_sequence"].isin(valid)]

# 항원 ID 부여
antigen2id = {s: i for i, s in enumerate(valid)}
df["antigen_id"] = df["antigen_sequence"].map(antigen2id)

df.to_csv("data/preprocessing_data/agab_contrastive.csv", index=False)
print(f"총 {len(df):,}건 | 항원 {df['antigen_id'].nunique():,}개")
