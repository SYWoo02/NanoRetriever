# split.py
# 항원 단위로 train/val/test 분할 (train/val/test 항원 겹침 없음)

import pandas as pd
import numpy as np

df = pd.read_csv("./data/preprocessing_data/agab_parsed.csv",
                 keep_default_na=False)

# 서열 중복 제거
df = df.drop_duplicates(subset=["heavy_sequence"]).reset_index(drop=True)
print(f"서열 중복 제거 후: {len(df):,}건 | 항원 {df['antigen_id'].nunique()}개")

# pos_key 생성
df["pos_key"] = (df["v_gene"].astype(str) + "|" +
                 df["j_gene"].astype(str) + "|" +
                 df["cdr3_len"].astype(str))

# 항원당 나노바디 2개↑만 유지
counts         = df.groupby("antigen_id")["heavy_sequence"].nunique()
valid_antigens = counts[counts >= 2].index
df             = df[df["antigen_id"].isin(valid_antigens)].reset_index(drop=True)
print(f"항원 필터 후: {len(df):,}건 | 항원 {df['antigen_id'].nunique()}개")

# 항원 단위 분할
np.random.seed(42)
antigens = df["antigen_id"].unique().tolist()
np.random.shuffle(antigens)
antigens = np.array(antigens)

n = len(antigens)
train_antigens = antigens[:int(n*0.8)]
val_antigens   = antigens[int(n*0.8):int(n*0.9)]
test_antigens  = antigens[int(n*0.9):]

df_train = df[df["antigen_id"].isin(train_antigens)].reset_index(drop=True)
df_val   = df[df["antigen_id"].isin(val_antigens)].reset_index(drop=True)
df_test  = df[df["antigen_id"].isin(test_antigens)].reset_index(drop=True)

train_seqs         = set(df_train["heavy_sequence"])
train_antigens_set = set(df_train["antigen_id"])
val_antigens_set   = set(df_val["antigen_id"])
test_antigens_set  = set(df_test["antigen_id"])
train_poskeys      = set(df_train["pos_key"])

print(f"\ntrain: {len(df_train):,}건 | 항원 {len(train_antigens_set)}개 | poskey {df_train['pos_key'].nunique()}개")
print(f"val  : {len(df_val):,}건   | 항원 {len(val_antigens_set)}개 | poskey {df_val['pos_key'].nunique()}개")
print(f"test : {len(df_test):,}건  | 항원 {len(test_antigens_set)}개 | poskey {df_test['pos_key'].nunique()}개")

print(f"\n항원 겹침 확인:")
print(f"  train∩val  : {len(train_antigens_set & val_antigens_set)}개  (목표: 0)")
print(f"  train∩test : {len(train_antigens_set & test_antigens_set)}개  (목표: 0)")
print(f"  val∩test   : {len(val_antigens_set & test_antigens_set)}개  (목표: 0)")

print(f"\nleakage 확인:")
print(f"  val  → train 동일 서열: {df_val['heavy_sequence'].isin(train_seqs).sum()}건  (목표: 0)")
print(f"  test → train 동일 서열: {df_test['heavy_sequence'].isin(train_seqs).sum()}건  (목표: 0)")

print(f"\n평가 가능성 확인 (val/test → train poskey 매칭):")
val_poskey_match  = df_val["pos_key"].isin(train_poskeys).sum()
test_poskey_match = df_test["pos_key"].isin(train_poskeys).sum()
print(f"  val  query 중 train poskey 매칭: {val_poskey_match}/{len(df_val)} ({val_poskey_match/len(df_val)*100:.1f}%)")
print(f"  test query 중 train poskey 매칭: {test_poskey_match}/{len(df_test)} ({test_poskey_match/len(df_test)*100:.1f}%)")

df_train.to_csv("./data/using_data/train.csv", index=False)
df_val.to_csv("./data/using_data/val.csv",     index=False)
df_test.to_csv("./data/using_data/test.csv",   index=False)
print("\n💾 저장 완료")