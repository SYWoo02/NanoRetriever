"""
compare_train_test_distribution.py

목적:
1) train vs test의 cdr3_len 분포 비교
2) train vs test의 v_gene 분포 비교
3) train vs test의 seq_len 분포 비교
4) distribution shift 확인

입력:
- TRAIN_FILE: parsed_indi2_vhh_candidates_dedup.csv
- TEST_FILE : plabdab_vhh_test_final.csv
"""

import pandas as pd
import numpy as np
from collections import Counter

TRAIN_FILE = "./vhh_candidates/parsed_indi2_vhh_candidates_dedup.csv"
TEST_FILE = "./testset_results/plabdab_vhh_test_final.csv"

CHUNK_SIZE = 100_000

TARGET_COLS = ["v_gene", "cdr3_len", "seq_len"]

def safe_counter_update(counter_obj, series):
    vc = series.value_counts(dropna=False)
    counter_obj.update(vc.to_dict())

def summarize_counter(counter_obj, name, topn=20):
    total = sum(counter_obj.values())
    print("\n" + "=" * 80)
    print(f"[{name}] total = {total:,}")
    print(f"unique = {len(counter_obj):,}")
    print("-" * 80)
    for k, v in counter_obj.most_common(topn):
        ratio = v / total if total > 0 else 0
        print(f"{str(k):>20} : {v:>10,} ({ratio:.4%})")

def counter_to_prob(counter_obj):
    total = sum(counter_obj.values())
    if total == 0:
        return {}
    return {k: v / total for k, v in counter_obj.items()}

def l1_distance(prob_a, prob_b):
    keys = set(prob_a.keys()) | set(prob_b.keys())
    return sum(abs(prob_a.get(k, 0.0) - prob_b.get(k, 0.0)) for k in keys)

def js_divergence(prob_a, prob_b, eps=1e-12):
    """
    Jensen-Shannon divergence
    """
    keys = set(prob_a.keys()) | set(prob_b.keys())
    p = np.array([prob_a.get(k, 0.0) for k in keys], dtype=float)
    q = np.array([prob_b.get(k, 0.0) for k in keys], dtype=float)

    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)

    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))
    jsd = 0.5 * (kl_pm + kl_qm)
    return float(jsd)

def describe_numeric_from_counter(counter_obj, name):
    values = []
    for k, v in counter_obj.items():
        try:
            k_num = float(k)
            values.extend([k_num] * int(v))
        except Exception:
            continue

    arr = np.array(values, dtype=float)
    if len(arr) == 0:
        print(f"\n[{name}] numeric summary unavailable")
        return

    print("\n" + "=" * 80)
    print(f"[{name}] numeric summary")
    print("-" * 80)
    print(f"count : {len(arr):,}")
    print(f"mean  : {arr.mean():.4f}")
    print(f"std   : {arr.std():.4f}")
    print(f"min   : {arr.min():.0f}")
    print(f"25%   : {np.percentile(arr, 25):.0f}")
    print(f"50%   : {np.percentile(arr, 50):.0f}")
    print(f"75%   : {np.percentile(arr, 75):.0f}")
    print(f"max   : {arr.max():.0f}")

def process_train_file(train_file):
    v_gene_counter = Counter()
    cdr3_counter = Counter()
    seq_len_counter = Counter()

    reader = pd.read_csv(
        train_file,
        usecols=TARGET_COLS,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    total_rows = 0
    for chunk_idx, chunk in enumerate(reader):
        total_rows += len(chunk)

        chunk["v_gene"] = chunk["v_gene"].fillna("N/A").astype(str)
        chunk["cdr3_len"] = pd.to_numeric(chunk["cdr3_len"], errors="coerce")
        chunk["seq_len"] = pd.to_numeric(chunk["seq_len"], errors="coerce")

        safe_counter_update(v_gene_counter, chunk["v_gene"])
        safe_counter_update(cdr3_counter, chunk["cdr3_len"].dropna().astype(int))
        safe_counter_update(seq_len_counter, chunk["seq_len"].dropna().astype(int))

        if chunk_idx % 10 == 0:
            print(f"[TRAIN] processed rows: {total_rows:,}")

    return v_gene_counter, cdr3_counter, seq_len_counter

def process_test_file(test_file):
    df = pd.read_csv(test_file, usecols=TARGET_COLS, low_memory=False)

    df["v_gene"] = df["v_gene"].fillna("N/A").astype(str)
    df["cdr3_len"] = pd.to_numeric(df["cdr3_len"], errors="coerce")
    df["seq_len"] = pd.to_numeric(df["seq_len"], errors="coerce")

    v_gene_counter = Counter(df["v_gene"])
    cdr3_counter = Counter(df["cdr3_len"].dropna().astype(int))
    seq_len_counter = Counter(df["seq_len"].dropna().astype(int))

    return v_gene_counter, cdr3_counter, seq_len_counter

def compare_distribution(train_counter, test_counter, name):
    train_prob = counter_to_prob(train_counter)
    test_prob = counter_to_prob(test_counter)

    l1 = l1_distance(train_prob, test_prob)
    jsd = js_divergence(train_prob, test_prob)

    print("\n" + "=" * 80)
    print(f"[{name}] distribution shift")
    print("-" * 80)
    print(f"L1 distance          : {l1:.6f}")
    print(f"Jensen-Shannon div.  : {jsd:.6f}")

def compare_top_overlap(train_counter, test_counter, name, topn=20):
    train_top = [k for k, _ in train_counter.most_common(topn)]
    test_top = [k for k, _ in test_counter.most_common(topn)]
    overlap = set(train_top) & set(test_top)

    print("\n" + "=" * 80)
    print(f"[{name}] top-{topn} overlap")
    print("-" * 80)
    print(f"train top-{topn}: {train_top}")
    print(f"test  top-{topn}: {test_top}")
    print(f"overlap count   : {len(overlap)}")
    print(f"overlap values  : {sorted(list(overlap), key=str)}")

def main():
    print("=" * 80)
    print("1) Processing TRAIN file")
    print("=" * 80)
    train_vgene, train_cdr3, train_seqlen = process_train_file(TRAIN_FILE)

    print("\n" + "=" * 80)
    print("2) Processing TEST file")
    print("=" * 80)
    test_vgene, test_cdr3, test_seqlen = process_test_file(TEST_FILE)

    # 요약 출력
    summarize_counter(train_vgene, "TRAIN v_gene")
    summarize_counter(test_vgene, "TEST v_gene")

    summarize_counter(train_cdr3, "TRAIN cdr3_len")
    summarize_counter(test_cdr3, "TEST cdr3_len")

    summarize_counter(train_seqlen, "TRAIN seq_len")
    summarize_counter(test_seqlen, "TEST seq_len")

    # 수치 요약
    describe_numeric_from_counter(train_cdr3, "TRAIN cdr3_len")
    describe_numeric_from_counter(test_cdr3, "TEST cdr3_len")

    describe_numeric_from_counter(train_seqlen, "TRAIN seq_len")
    describe_numeric_from_counter(test_seqlen, "TEST seq_len")

    # 분포 차이
    compare_distribution(train_vgene, test_vgene, "v_gene")
    compare_distribution(train_cdr3, test_cdr3, "cdr3_len")
    compare_distribution(train_seqlen, test_seqlen, "seq_len")

    # top overlap
    compare_top_overlap(train_vgene, test_vgene, "v_gene", topn=10)
    compare_top_overlap(train_cdr3, test_cdr3, "cdr3_len", topn=10)
    compare_top_overlap(train_seqlen, test_seqlen, "seq_len", topn=10)

if __name__ == "__main__":
    main()