# 확인 코드
import pandas as pd

df_test = pd.read_csv("./data/using_data/test.csv", keep_default_na=False)
df_test["pos_key"] = (df_test["v_gene"].astype(str) + "|" +
                      df_test["j_gene"].astype(str) + "|" +
                      df_test["cdr3_len"].astype(str))

counts = df_test.groupby("pos_key").size().sort_values(ascending=False)
print(f"전체 poskey 수: {len(counts)}개")
print(f"\n상위 10개 poskey 나노바디 수:")
print(counts.head(10).to_string())
print(f"\nTop-10 나노바디 수 합계: {counts.head(10).sum()}건 / {len(df_test)}건 ({counts.head(10).sum()/len(df_test)*100:.1f}%)")