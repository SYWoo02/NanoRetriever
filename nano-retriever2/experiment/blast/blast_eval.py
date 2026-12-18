# blast_eval.py
import pandas as pd
import numpy as np
from collections import defaultdict

# ── 데이터 로딩
df_train = pd.read_csv("./data/using_data/train.csv", keep_default_na=False)
df_val   = pd.read_csv("./data/using_data/val.csv",   keep_default_na=False)
df_test  = pd.read_csv("./data/using_data/test.csv",  keep_default_na=False)

df_ref = pd.concat([df_train, df_val]).reset_index(drop=True)

# pos_key 생성
for df in [df_ref, df_test]:
    df["pos_key"] = (df["v_gene"].astype(str) + "|" +
                     df["j_gene"].astype(str) + "|" +
                     df["cdr3_len"].astype(str))

# sequence_id → pos_key 매핑
ref_id2poskey  = dict(zip(df_ref["sequence_id"].astype(str),  df_ref["pos_key"]))
test_id2poskey = dict(zip(df_test["sequence_id"].astype(str), df_test["pos_key"]))
ref_poskeys = set(df_ref["pos_key"])

# ── BLAST 결과 로딩
blast_df = pd.read_csv(
    "./experiment_1/blast/results/results.txt",
    sep="\t",
    header=None,
    names=["query_id", "subject_id", "bitscore"]
)
print(f"BLAST 결과: {len(blast_df):,}행")

# query별 top-10 정렬
blast_df = blast_df.sort_values(["query_id", "bitscore"], ascending=[True, False])
blast_top10 = blast_df.groupby("query_id").head(10).reset_index(drop=True)

# ── 평가
topk_list = [1, 5, 10]
recall_hits = defaultdict(int)
rr_list     = []
n_eval      = 0

# n_eval 기준을 poskey 매칭된 전체로 변경
# 정답이 top-10에 없어도 분모에 포함

n_total = 0  # poskey가 ref에 있는 query 수

for query_id, group in blast_top10.groupby("query_id"):
    q_poskey = test_id2poskey.get(str(query_id))
    if q_poskey is None:
        continue
    # poskey가 ref에 있는지 확인
    if q_poskey not in ref_poskeys:
        continue

    n_total += 1
    ranked_poskeys = [ref_id2poskey.get(str(sid)) for sid in group["subject_id"]]

    for k in topk_list:
        if any(ranked_poskeys[j] == q_poskey for j in range(min(k, len(ranked_poskeys)))):
            recall_hits[k] += 1

    rr = next((1.0/(r+1) for r, pk in enumerate(ranked_poskeys)
               if pk == q_poskey), 0.0)
    rr_list.append(rr)

print(f"\n📊 BLAST (poskey 기준, n={n_total}):")
for k in topk_list:
    print(f"  Recall@{k}  : {recall_hits[k]/max(n_total,1):.4f}")
print(f"  MRR       : {sum(rr_list)/max(n_total,1):.4f}")
print(f"  n_eval    : {n_total}")

print("====================================================================")
print(f"전체 test query: {len(df_test)}건")
print(f"BLAST 결과 있는 query: {blast_top10['query_id'].nunique()}건")
print(f"poskey 매칭된 query: {n_eval}건")

print("====================================================================")
# 공통 query만 추출해서 재평가
blast_query_ids = set(blast_top10["query_id"].astype(str))

# test에서 BLAST가 평가한 query만
df_test_common = df_test[df_test["sequence_id"].astype(str).isin(blast_query_ids)]
df_test_common = df_test_common[df_test_common["pos_key"].isin(set(df_ref["pos_key"]))]
print(f"공통 평가 query: {len(df_test_common)}건")
df_test_common.to_csv("./data/using_data/test_common.csv", index=False)