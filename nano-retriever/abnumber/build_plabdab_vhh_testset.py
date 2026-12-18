"""
build_plabdab_vhh_testset.py

입력:
- vhh_sequences.csv                     # PLAbDab-nano에서 받은 VHH 서열 파일
- parsed_indi2_vhh_candidates_dedup.csv # 학습용 VHH 데이터셋

출력:
- plabdab_vhh_test_candidates.csv
- plabdab_vhh_test_final.csv

기능:
1) PLAbDab VHH 서열 품질 필터
2) abNumber로 재파싱 및 검증
3) 내부 dedup
4) 학습셋과 exact overlap 제거
"""

import os
import re
import hashlib
from multiprocessing import Pool, cpu_count

import pandas as pd
from abnumber import Chain
from tqdm import tqdm

# =========================
# 경로 설정
# =========================
PLABDAB_INPUT = "./vhh_sequences.csv"
TRAIN_FILE = "./vhh_candidates/parsed_indi2_vhh_candidates_dedup.csv"
OUTPUT_DIR = "./testset_results"

CANDIDATE_FILE = os.path.join(OUTPUT_DIR, "plabdab_vhh_test_candidates.csv")
FINAL_TEST_FILE = os.path.join(OUTPUT_DIR, "plabdab_vhh_test_final.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# 처리 설정
# =========================
CHUNK_SIZE = 20_000
NUM_CORES = max(1, cpu_count() - 1)

# =========================
# 검증 기준
# =========================
MIN_SEQ_LEN = 90
MAX_SEQ_LEN = 140
MIN_CDR3_LEN = 12
MAX_CDR3_LEN = 30
VALID_FR4_PREFIXES = ("WG", "FG")
VALID_AA_REGEX = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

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
    text = normalize_str(text).upper()
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()

def load_train_sequence_hashes(train_file: str) -> set:
    """
    학습셋의 full_sequence를 해시로 읽어 exact overlap 제거용 set 생성
    """
    if not os.path.exists(train_file):
        raise FileNotFoundError(f"학습 파일이 없습니다: {train_file}")

    hashes = set()
    reader = pd.read_csv(
        train_file,
        usecols=["full_sequence"],
        chunksize=100_000,
        low_memory=False
    )

    for chunk in tqdm(reader, desc="Loading train sequence hashes"):
        chunk["full_sequence"] = chunk["full_sequence"].fillna("").astype(str).str.upper()
        for seq in chunk["full_sequence"]:
            if seq:
                hashes.add(hash_text(seq))

    return hashes

# =========================
# 파싱/검증 worker
# =========================

def extract_region(chain: Chain, attr_name: str) -> str:
    seq = getattr(chain, attr_name, None)
    return str(seq) if seq else ""

def process_sequence_record(row: dict) -> dict:
    """
    PLAbDab row 하나를 받아 abNumber 파싱 + 검증 결과 반환
    """
    seq_id = normalize_str(row.get("ID", ""))
    sequence = normalize_str(row.get("sequence", "")).upper()

    result = dict(row)

    # 기본 품질 필터
    seq_len = len(sequence)
    aa_valid = is_valid_amino_acid_sequence(sequence)
    seq_len_valid = MIN_SEQ_LEN <= seq_len <= MAX_SEQ_LEN

    result["sequence"] = sequence
    result["seq_len"] = seq_len
    result["aa_valid"] = aa_valid
    result["seq_len_valid"] = seq_len_valid

    if not sequence or (not aa_valid) or (not seq_len_valid):
        result.update({
            "full_sequence": sequence,
            "v_gene": "N/A",
            "j_gene": "N/A",
            "fr1": "",
            "cdr1": "",
            "fr2": "",
            "cdr2": "",
            "fr3": "",
            "cdr3": "",
            "fr4": "",
            "status": "fail_basic_filter",
            "reconstruction_match": False,
            "fr3_endswith_c": False,
            "fr4_starts_valid": False,
            "cdr3_len": 0,
            "cdr3_len_valid": False,
            "is_valid": False,
            "validation_reason": "basic_filter_failed"
        })
        return result

    try:
        chain = Chain(sequence, scheme="imgt", assign_germline=True)

        v_gene = getattr(chain, "v_gene", None) or "N/A"
        j_gene = getattr(chain, "j_gene", None) or "N/A"

        fr1 = extract_region(chain, "fr1_seq")
        cdr1 = extract_region(chain, "cdr1_seq")
        fr2 = extract_region(chain, "fr2_seq")
        cdr2 = extract_region(chain, "cdr2_seq")
        fr3 = extract_region(chain, "fr3_seq")
        cdr3 = extract_region(chain, "cdr3_seq")
        fr4 = extract_region(chain, "fr4_seq")

        reconstructed = fr1 + cdr1 + fr2 + cdr2 + fr3 + cdr3 + fr4
        reconstruction_match = (sequence == reconstructed)

        fr3_endswith_c = fr3.endswith("C")
        fr4_starts_valid = fr4.startswith(VALID_FR4_PREFIXES)
        cdr3_len = len(cdr3)
        cdr3_len_valid = MIN_CDR3_LEN <= cdr3_len <= MAX_CDR3_LEN

        is_valid = (
            reconstruction_match and
            fr3_endswith_c and
            fr4_starts_valid and
            cdr3_len_valid
        )

        reasons = []
        if not reconstruction_match:
            reasons.append("reconstruction_mismatch")
        if not fr3_endswith_c:
            reasons.append("fr3_not_end_C")
        if not fr4_starts_valid:
            reasons.append("fr4_invalid_start")
        if not cdr3_len_valid:
            reasons.append(f"cdr3_len_out_of_range({cdr3_len})")

        result.update({
            "full_sequence": sequence,
            "v_gene": v_gene,
            "j_gene": j_gene,
            "fr1": fr1,
            "cdr1": cdr1,
            "fr2": fr2,
            "cdr2": cdr2,
            "fr3": fr3,
            "cdr3": cdr3,
            "fr4": fr4,
            "status": "success_abnumber",
            "reconstruction_match": reconstruction_match,
            "fr3_endswith_c": fr3_endswith_c,
            "fr4_starts_valid": fr4_starts_valid,
            "cdr3_len": cdr3_len,
            "cdr3_len_valid": cdr3_len_valid,
            "is_valid": is_valid,
            "validation_reason": "valid" if is_valid else ";".join(reasons)
        })
        return result

    except Exception as e:
        result.update({
            "full_sequence": sequence,
            "v_gene": "N/A",
            "j_gene": "N/A",
            "fr1": "",
            "cdr1": "",
            "fr2": "",
            "cdr2": "",
            "fr3": "",
            "cdr3": "",
            "fr4": "",
            "status": f"fail_parse: {str(e)}",
            "reconstruction_match": False,
            "fr3_endswith_c": False,
            "fr4_starts_valid": False,
            "cdr3_len": 0,
            "cdr3_len_valid": False,
            "is_valid": False,
            "validation_reason": "parse_failed"
        })
        return result

# =========================
# 1단계: PLAbDab VHH candidate 생성
# =========================

def build_plabdab_candidates():
    print("=" * 80)
    print("STEP 1. Build PLAbDab VHH candidate set")
    print(f"INPUT  : {PLABDAB_INPUT}")
    print(f"OUTPUT : {CANDIDATE_FILE}")
    print(f"CORES  : {NUM_CORES}")
    print("=" * 80)

    if not os.path.exists(PLABDAB_INPUT):
        raise FileNotFoundError(f"입력 파일이 없습니다: {PLABDAB_INPUT}")

    if os.path.exists(CANDIDATE_FILE):
        os.remove(CANDIDATE_FILE)

    reader = pd.read_csv(
        PLABDAB_INPUT,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    total_loaded = 0
    total_valid = 0
    chunk_idx = 0

    with Pool(NUM_CORES) as pool:
        for chunk in tqdm(reader, desc="Processing PLAbDab chunks"):
            total_loaded += len(chunk)

            # sequence 컬럼 필수
            if "sequence" not in chunk.columns:
                raise ValueError("입력 파일에 'sequence' 컬럼이 없습니다.")

            records = chunk.to_dict("records")
            results = pool.map(process_sequence_record, records)
            result_df = pd.DataFrame(results)

            valid_df = result_df[result_df["is_valid"]].copy()
            total_valid += len(valid_df)

            append_to_csv(valid_df, CANDIDATE_FILE)

            print("\n" + "-" * 80)
            print(f"[Chunk {chunk_idx}]")
            print(f"loaded rows   : {len(chunk):,}")
            print(f"valid rows    : {len(valid_df):,}")

            if not valid_df.empty:
                preview_cols = ["ID", "sequence", "v_gene", "cdr3_len", "fr4"]
                preview_cols = [c for c in preview_cols if c in valid_df.columns]
                print(valid_df[preview_cols].head(5).to_string(index=False))
            else:
                print("No valid rows in this chunk.")
            print("-" * 80)

            chunk_idx += 1

    print("\n" + "=" * 80)
    print("STEP 1 finished")
    print(f"Total loaded rows : {total_loaded:,}")
    print(f"Total valid rows  : {total_valid:,}")
    print(f"Saved file        : {CANDIDATE_FILE}")
    print("=" * 80)

# =========================
# 2단계: 내부 dedup + 학습셋 overlap 제거
# =========================

def build_final_testset():
    print("\n" + "=" * 80)
    print("STEP 2. Build final PLAbDab test set")
    print(f"INPUT  : {CANDIDATE_FILE}")
    print(f"TRAIN  : {TRAIN_FILE}")
    print(f"OUTPUT : {FINAL_TEST_FILE}")
    print("=" * 80)

    if not os.path.exists(CANDIDATE_FILE):
        raise FileNotFoundError(f"후보 파일이 없습니다: {CANDIDATE_FILE}")

    if os.path.exists(FINAL_TEST_FILE):
        os.remove(FINAL_TEST_FILE)

    train_hashes = load_train_sequence_hashes(TRAIN_FILE)

    seen_test_seq = set()
    total_before = 0
    total_after = 0
    overlap_removed = 0
    internal_dup_removed = 0

    reader = pd.read_csv(
        CANDIDATE_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk_idx, chunk in enumerate(tqdm(reader, desc="Filtering final test set")):
        total_before += len(chunk)
        keep_rows = []

        for _, row in chunk.iterrows():
            seq = normalize_str(row.get("full_sequence", "")).upper()
            if not seq:
                continue

            seq_h = hash_text(seq)

            # 학습셋과 exact overlap 제거
            if seq_h in train_hashes:
                overlap_removed += 1
                continue

            # 테스트셋 내부 중복 제거
            if seq_h in seen_test_seq:
                internal_dup_removed += 1
                continue

            seen_test_seq.add(seq_h)
            keep_rows.append(row)

        if keep_rows:
            out_df = pd.DataFrame(keep_rows)
            append_to_csv(out_df, FINAL_TEST_FILE)
            total_after += len(out_df)

        print(f"\n[Chunk {chunk_idx}] before={len(chunk):,}, kept={len(keep_rows):,}")

    print("\n" + "=" * 80)
    print("STEP 2 finished")
    print(f"Candidate rows         : {total_before:,}")
    print(f"Final test rows        : {total_after:,}")
    print(f"Removed train overlap  : {overlap_removed:,}")
    print(f"Removed internal dups  : {internal_dup_removed:,}")
    print(f"Saved file             : {FINAL_TEST_FILE}")
    print("=" * 80)

# =========================
# 메인
# =========================

def main():
    build_plabdab_candidates()
    build_final_testset()

    if os.path.exists(FINAL_TEST_FILE):
        try:
            df = pd.read_csv(FINAL_TEST_FILE, nrows=10)
            print("\n[Top 10 final test rows]")
            cols = ["ID", "sequence", "v_gene", "cdr3_len", "fr4", "source", "organism"]
            cols = [c for c in cols if c in df.columns]
            print(df[cols].to_string(index=False))
        except Exception as e:
            print(f"미리보기 출력 실패: {e}")

if __name__ == "__main__":
    main()