"""
abnumber_indi2_VHH.py

입력:
- parsed_indi2_success.csv

출력:
- parsed_indi2_vhh_candidates.csv
- parsed_indi2_vhh_candidates_dedup.csv

목적:
- parsed_indi2_success.csv (전체 항체 혼합 데이터)에서
  VHH 후보 dataset을 추출

핵심 전략:
1) chunk 기반 처리 (3.4GB 대응)
2) 빠른 pre-filter로 후보 축소
3) fr2에서 hallmark 계산 (abnumber 재호출 제거)
4) rule-based VHH 후보 필터 적용
5) dedup 저장
"""

import os
import re
import time
import hashlib
from multiprocessing import Pool, cpu_count

import pandas as pd
from tqdm import tqdm

# =========================
# 경로 설정
# =========================
INPUT_FILE = "./abnumber/indi2_parsed/parsed_indi2_success.csv"
OUTPUT_DIR = "./data/INDI2_VHH"

VHH_CANDIDATE_FILE = os.path.join(OUTPUT_DIR, "parsed_indi2_vhh_candidates.csv")
VHH_DEDUP_FILE = os.path.join(OUTPUT_DIR, "INDI2_nanobody_sequences.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# 처리 설정
# =========================
CHUNK_SIZE = 50_000
NUM_CORES = max(1, cpu_count() - 1)

# =========================
# 규칙 설정
# =========================

# 참고용 VHH-like hallmark motif (IMGT 42,49,50,52)
# 지금은 hard filter가 아니라 annotation 용도로 저장
VHH_HALLMARKS = {
    "FERF", "FERG", "YQRL", "VGLW",
    "YERL", "YERF", "FERL", "YERW",
    "FERA", "YQRF", "FGRG"
}

# 필터 기준
MIN_SEQ_LEN = 90
MAX_SEQ_LEN = 140
MIN_CDR3_LEN = 12
MAX_CDR3_LEN = 30

VALID_AA_REGEX = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

# 입력에서 읽을 컬럼
INPUT_COLUMNS = [
    "sequence_id", "full_sequence", "v_gene", "j_gene",
    "fr1", "cdr1", "fr2", "cdr2", "fr3", "cdr3", "fr4",
    "status", "reconstruction_match", "fr3_endswith_c",
    "fr4_starts_valid", "cdr3_len", "cdr3_len_valid",
    "is_valid", "validation_reason"
]

STR_COLUMNS = [
    "sequence_id", "full_sequence", "v_gene", "j_gene",
    "fr1", "cdr1", "fr2", "cdr2", "fr3", "cdr3", "fr4",
    "status", "validation_reason"
]

# =========================
# 유틸 함수
# =========================

def normalize_str(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()

def is_valid_amino_acid_sequence(seq: str) -> bool:
    seq = normalize_str(seq).upper()
    return bool(VALID_AA_REGEX.fullmatch(seq))

def is_heavy_chain_gene(v_gene: str) -> bool:
    """
    IGHV만 남기고 light chain(IGKV/IGLV)는 제거
    """
    v_gene = normalize_str(v_gene).upper()
    return v_gene.startswith("IGHV")

def append_to_csv(df: pd.DataFrame, filepath: str):
    if df.empty:
        return
    file_exists = os.path.exists(filepath)
    df.to_csv(
        filepath,
        mode="a",
        header=not file_exists,
        index=False,
        encoding="utf-8-sig"
    )

def hash_text(text: str) -> str:
    text = normalize_str(text)
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()

def hash_pair(a: str, b: str) -> str:
    joined = f"{normalize_str(a)}||{normalize_str(b)}"
    return hashlib.blake2b(joined.encode("utf-8"), digest_size=16).hexdigest()

def extract_hallmark_from_fr2(fr2: str) -> str:
    """
    IMGT FR2는 보통 39~55 위치.
    hallmark 위치 42,49,50,52는 FR2 내부 인덱스 3,10,11,13에 해당.
      - 42 -> fr2[3]
      - 49 -> fr2[10]
      - 50 -> fr2[11]
      - 52 -> fr2[13]

    fr2 길이가 충분하지 않으면 FAIL 반환.
    """
    fr2 = normalize_str(fr2).upper()

    if len(fr2) < 14:
        return "FAIL"

    try:
        aa42 = fr2[3]
        aa49 = fr2[10]
        aa50 = fr2[11]
        aa52 = fr2[13]
        return aa42 + aa49 + aa50 + aa52
    except Exception:
        return "FAIL"

def hallmark_is_vhh_like(motif: str) -> bool:
    motif = normalize_str(motif).upper()
    return motif in VHH_HALLMARKS

# =========================
# multiprocessing worker
# =========================

def process_candidate_record(row: dict) -> dict:
    """
    빠른 pre-filter를 통과한 row에 대해
    fr2 기반 hallmark 계산 + VHH 후보 판정
    """
    full_seq = normalize_str(row.get("full_sequence", "")).upper()
    v_gene = normalize_str(row.get("v_gene", ""))
    fr2 = normalize_str(row.get("fr2", "")).upper()
    cdr3_len_raw = row.get("cdr3_len", 0)

    try:
        cdr3_len = int(cdr3_len_raw) if pd.notna(cdr3_len_raw) else 0
    except Exception:
        cdr3_len = 0

    is_valid = bool(row.get("is_valid", False))
    fr4_starts_valid = bool(row.get("fr4_starts_valid", False))

    seq_len = len(full_seq)
    aa_valid = is_valid_amino_acid_sequence(full_seq)
    heavy_flag = is_heavy_chain_gene(v_gene)
    seq_len_flag = MIN_SEQ_LEN <= seq_len <= MAX_SEQ_LEN
    cdr3_len_flag = MIN_CDR3_LEN <= cdr3_len <= MAX_CDR3_LEN

    hallmark = extract_hallmark_from_fr2(fr2)
    hallmark_flag = hallmark_is_vhh_like(hallmark)

    # hallmark는 참고 컬럼으로 저장하고,
    # 현재 후보 판정에서는 hard filter로 사용하지 않음
    is_vhh_candidate = (
        is_valid and
        aa_valid and
        heavy_flag and
        seq_len_flag and
        fr4_starts_valid and
        cdr3_len_flag
    )

    reasons = []
    if is_valid:
        reasons.append("valid_parse")
    if aa_valid:
        reasons.append("aa_ok")
    if heavy_flag:
        reasons.append("heavy_chain_gene")
    else:
        reasons.append("not_heavy_chain_gene")
    if seq_len_flag:
        reasons.append(f"seq_len_ok({seq_len})")
    else:
        reasons.append(f"seq_len_out({seq_len})")
    if fr4_starts_valid:
        reasons.append("fr4_ok")
    else:
        reasons.append("fr4_bad")
    if cdr3_len_flag:
        reasons.append(f"cdr3_len_ok({cdr3_len})")
    else:
        reasons.append(f"cdr3_len_out({cdr3_len})")
    if hallmark_flag:
        reasons.append(f"hallmark:{hallmark}")
    else:
        reasons.append(f"hallmark_noncanonical:{hallmark}")

    row["seq_len"] = seq_len
    row["is_heavy_chain_gene"] = heavy_flag
    row["hallmark_42_49_50_52"] = hallmark
    row["hallmark_is_vhh_like"] = hallmark_flag
    row["is_vhh_candidate"] = is_vhh_candidate
    row["vhh_filter_reason"] = ";".join(reasons)

    return row

# =========================
# 빠른 pre-filter
# =========================

def quick_prefilter(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    벡터화된 빠른 필터
    """
    for col in STR_COLUMNS:
        if col in chunk.columns:
            chunk[col] = chunk[col].fillna("").astype(str)

    if "is_valid" in chunk.columns:
        chunk["is_valid"] = chunk["is_valid"].fillna(False).astype(bool)

    if "fr4_starts_valid" in chunk.columns:
        chunk["fr4_starts_valid"] = chunk["fr4_starts_valid"].fillna(False).astype(bool)

    if "cdr3_len" in chunk.columns:
        chunk["cdr3_len"] = pd.to_numeric(chunk["cdr3_len"], errors="coerce").fillna(0).astype("int16")

    chunk["seq_len"] = chunk["full_sequence"].str.len().fillna(0).astype("int16")
    chunk["is_heavy_chain_gene"] = chunk["v_gene"].str.upper().str.startswith("IGHV", na=False)
    chunk["aa_valid"] = chunk["full_sequence"].str.upper().str.fullmatch(
        r"[ACDEFGHIKLMNPQRSTVWY]+",
        na=False
    )

    prefiltered = chunk[
        (chunk["is_valid"]) &
        (chunk["is_heavy_chain_gene"]) &
        (chunk["fr4_starts_valid"]) &
        (chunk["cdr3_len"] >= MIN_CDR3_LEN) &
        (chunk["cdr3_len"] <= MAX_CDR3_LEN) &
        (chunk["seq_len"] >= MIN_SEQ_LEN) &
        (chunk["seq_len"] <= MAX_SEQ_LEN) &
        (chunk["aa_valid"])
    ].copy()

    if "aa_valid" in prefiltered.columns:
        prefiltered.drop(columns=["aa_valid"], inplace=True)

    return prefiltered

# =========================
# 1차 패스: 후보군 생성
# =========================

def build_vhh_candidates():
    print("=" * 80)
    print("STEP 1. Build VHH candidate file")
    print(f"INPUT      : {INPUT_FILE}")
    print(f"OUTPUT     : {VHH_CANDIDATE_FILE}")
    print(f"CHUNK SIZE : {CHUNK_SIZE}")
    print(f"CPU CORES  : {NUM_CORES}")
    print("=" * 80)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"입력 파일이 없습니다: {INPUT_FILE}")

    if os.path.exists(VHH_CANDIDATE_FILE):
        os.remove(VHH_CANDIDATE_FILE)

    reader = pd.read_csv(
        INPUT_FILE,
        usecols=INPUT_COLUMNS,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    total_loaded = 0
    total_prefiltered = 0
    total_candidates = 0
    chunk_idx = 0

    start_time = time.time()

    with Pool(NUM_CORES) as pool:
        for chunk in tqdm(reader, desc="Processing chunks"):
            chunk_start = time.time()
            total_loaded += len(chunk)

            prefiltered = quick_prefilter(chunk)
            total_prefiltered += len(prefiltered)

            if prefiltered.empty:
                print(f"\n[Chunk {chunk_idx}] no rows after pre-filter")
                chunk_idx += 1
                continue

            records = prefiltered.to_dict("records")
            results = pool.map(process_candidate_record, records)
            result_df = pd.DataFrame(results)

            vhh_df = result_df[result_df["is_vhh_candidate"]].copy()
            total_candidates += len(vhh_df)

            append_to_csv(vhh_df, VHH_CANDIDATE_FILE)

            print("\n" + "-" * 80)
            print(f"[Chunk {chunk_idx}]")
            print(f"loaded rows       : {len(chunk):,}")
            print(f"after pre-filter  : {len(prefiltered):,}")
            print(f"VHH kept          : {len(vhh_df):,}")
            print(f"elapsed(chunk)    : {time.time() - chunk_start:.2f} sec")

            if not result_df.empty:
                print("\n[Hallmark top 20]")
                print(result_df["hallmark_42_49_50_52"].value_counts(dropna=False).head(20).to_string())

            if not vhh_df.empty:
                preview_cols = [
                    "sequence_id", "v_gene", "seq_len", "cdr3_len",
                    "hallmark_42_49_50_52", "full_sequence"
                ]
                preview_cols = [c for c in preview_cols if c in vhh_df.columns]
                print("\n[Top 5 kept rows]")
                print(vhh_df[preview_cols].head(5).to_string(index=False))
            else:
                print("No VHH candidates in this chunk.")

            print("-" * 80)
            chunk_idx += 1

    elapsed = (time.time() - start_time) / 60
    print("\n" + "=" * 80)
    print("STEP 1 finished")
    print(f"Total loaded rows       : {total_loaded:,}")
    print(f"Total pre-filtered rows : {total_prefiltered:,}")
    print(f"Total VHH rows          : {total_candidates:,}")
    print(f"Saved file              : {VHH_CANDIDATE_FILE}")
    print(f"Elapsed time            : {elapsed:.2f} min")
    print("=" * 80)

# =========================
# 2차 패스: dedup
# =========================

def dedup_vhh_candidates():
    print("\n" + "=" * 80)
    print("STEP 2. Deduplicate VHH candidates")
    print(f"INPUT  : {VHH_CANDIDATE_FILE}")
    print(f"OUTPUT : {VHH_DEDUP_FILE}")
    print("=" * 80)

    if not os.path.exists(VHH_CANDIDATE_FILE):
        raise FileNotFoundError(f"후보 파일이 없습니다: {VHH_CANDIDATE_FILE}")

    if os.path.exists(VHH_DEDUP_FILE):
        os.remove(VHH_DEDUP_FILE)

    seen_sequence_id = set()
    seen_full_sequence = set()
    seen_fullseq_cdr3 = set()

    total_before = 0
    total_after = 0
    chunk_idx = 0

    reader = pd.read_csv(
        VHH_CANDIDATE_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk in tqdm(reader, desc="Deduplicating chunks"):
        total_before += len(chunk)
        keep_rows = []

        for _, row in chunk.iterrows():
            sid = normalize_str(row.get("sequence_id", ""))
            full_seq = normalize_str(row.get("full_sequence", "")).upper()
            cdr3 = normalize_str(row.get("cdr3", "")).upper()

            sid_h = hash_text(sid)
            seq_h = hash_text(full_seq)
            pair_h = hash_pair(full_seq, cdr3)

            if sid_h in seen_sequence_id:
                continue
            if seq_h in seen_full_sequence:
                continue
            if pair_h in seen_fullseq_cdr3:
                continue

            seen_sequence_id.add(sid_h)
            seen_full_sequence.add(seq_h)
            seen_fullseq_cdr3.add(pair_h)
            keep_rows.append(row)

        if keep_rows:
            dedup_chunk = pd.DataFrame(keep_rows)
            append_to_csv(dedup_chunk, VHH_DEDUP_FILE)
            total_after += len(dedup_chunk)

        print(f"\n[Dedup Chunk {chunk_idx}] before={len(chunk):,}, kept={len(keep_rows):,}")
        chunk_idx += 1

    print("\n" + "=" * 80)
    print("STEP 2 finished")
    print(f"Total candidate rows : {total_before:,}")
    print(f"Total dedup rows     : {total_after:,}")
    print(f"Saved file           : {VHH_DEDUP_FILE}")
    print("=" * 80)

# =========================
# 메인
# =========================

def main():
    overall_start = time.time()

    print("=" * 80)
    print("VHH dataset building started")
    print(f"INPUT : {INPUT_FILE}")
    print(f"OUT 1 : {VHH_CANDIDATE_FILE}")
    print(f"OUT 2 : {VHH_DEDUP_FILE}")
    print("=" * 80)

    build_vhh_candidates()
    dedup_vhh_candidates()

    if os.path.exists(VHH_DEDUP_FILE):
        try:
            final_df = pd.read_csv(VHH_DEDUP_FILE, nrows=10)
            print("\n[Top 10 VHH candidates after dedup]")
            preview_cols = [
                "sequence_id", "v_gene", "seq_len", "cdr3_len",
                "hallmark_42_49_50_52", "full_sequence"
            ]
            preview_cols = [c for c in preview_cols if c in final_df.columns]
            print(final_df[preview_cols].to_string(index=False))
        except Exception as e:
            print(f"최종 미리보기 출력 실패: {e}")

    elapsed = (time.time() - overall_start) / 60
    print("\nDone.")
    print(f"Total elapsed time: {elapsed:.2f} min")

if __name__ == "__main__":
    main()