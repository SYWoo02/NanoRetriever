import pandas as pd

# 데이터 로딩
df_train = pd.read_csv("./data/using_data/train.csv", keep_default_na=False)
df_val   = pd.read_csv("./data/using_data/val.csv",   keep_default_na=False)
df_test  = pd.read_csv("./data/using_data/test.csv",  keep_default_na=False)

# pos_key 생성 함수
def add_poskey(df):
    df = df.copy()
    df["pos_key"] = (df["v_gene"].astype(str) + "|" +
                     df["j_gene"].astype(str) + "|" +
                     df["cdr3_len"].astype(str))
    return df

df_train = add_poskey(df_train)
df_val   = add_poskey(df_val)
df_test  = add_poskey(df_test)
df_all   = pd.concat([df_train, df_val, df_test])

# ── 전체 데이터 poskey 현황
print("=" * 50)
print("[전체 데이터 poskey 현황]")
print(f"  전체 poskey 수    : {df_all['pos_key'].nunique()}개")
print(f"  train poskey 수   : {df_train['pos_key'].nunique()}개")
print(f"  val poskey 수     : {df_val['pos_key'].nunique()}개")
print(f"  test poskey 수    : {df_test['pos_key'].nunique()}개")

# ── poskey 겹침 확인
train_poskeys = set(df_train["pos_key"].unique())
val_poskeys   = set(df_val["pos_key"].unique())
test_poskeys  = set(df_test["pos_key"].unique())

print("\n[poskey 겹침 현황]")
print(f"  train ∩ val  : {len(train_poskeys & val_poskeys)}개")
print(f"  train ∩ test : {len(train_poskeys & test_poskeys)}개")
print(f"  val ∩ test   : {len(val_poskeys & test_poskeys)}개")

# ── leakage 확인 (동일 서열)
print("\n[leakage 확인 - 동일 서열]")
train_seqs = set(df_train["heavy_sequence"].unique())
val_seqs   = set(df_val["heavy_sequence"].unique())
test_seqs  = set(df_test["heavy_sequence"].unique())

print(f"  val → train 동일 서열  : {len(val_seqs & train_seqs)}건")
print(f"  test → train 동일 서열 : {len(test_seqs & train_seqs)}건")
print(f"  test → val 동일 서열   : {len(test_seqs & val_seqs)}건")

# ── 항원 leakage 확인
print("\n[leakage 확인 - 항원]")
train_ag = set(df_train["antigen_id"].unique())
val_ag   = set(df_val["antigen_id"].unique())
test_ag  = set(df_test["antigen_id"].unique())

print(f"  train ∩ val 항원  : {len(train_ag & val_ag)}개")
print(f"  train ∩ test 항원 : {len(train_ag & test_ag)}개")
print(f"  val ∩ test 항원   : {len(val_ag & test_ag)}개")