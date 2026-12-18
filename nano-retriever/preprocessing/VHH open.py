import pandas as pd
from collections import Counter

FILE = "./vhh_candidates/parsed_indi2_vhh_candidates_dedup.csv"
CHUNK_SIZE = 100_000

total_rows = 0
hallmark_counter = Counter()
v_gene_counter = Counter()
cdr3_lengths = []
vhh_like_count = 0

reader = pd.read_csv(FILE, chunksize=CHUNK_SIZE)

for chunk_idx, chunk in enumerate(reader):
    print(f"[Chunk {chunk_idx}] processing...")

    total_rows += len(chunk)

    # hallmark 분포
    hallmark_counter.update(chunk["hallmark_42_49_50_52"].value_counts().to_dict())

    # v_gene 분포
    v_gene_counter.update(chunk["v_gene"].value_counts().to_dict())

    # cdr3_len
    cdr3_lengths.extend(chunk["cdr3_len"].dropna().tolist())

    # VHH-like 비율
    vhh_like_count += chunk["hallmark_is_vhh_like"].sum()

print("\n====================")
print("총 row 수:", total_rows)

# hallmark top 20
print("\n[Hallmark top 20]")
for k, v in hallmark_counter.most_common(20):
    print(k, v)

# VHH-like 비율
print("\n[VHH-like 비율]")
print(vhh_like_count / total_rows)

# v_gene top 20
print("\n[v_gene top 20]")
for k, v in v_gene_counter.most_common(20):
    print(k, v)

# cdr3 통계
import numpy as np
cdr3_array = np.array(cdr3_lengths)

print("\n[CDR3 통계]")
print("mean:", cdr3_array.mean())
print("min:", cdr3_array.min())
print("max:", cdr3_array.max())
print("std:", cdr3_array.std())