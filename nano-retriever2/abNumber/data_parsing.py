"""
data_parsing.py
agab_contrastive.csv → abNumber 파싱 + 검증 + 유효하지 않은 서열 필터링
"""

import os
import time
from multiprocessing import Pool, cpu_count

import pandas as pd
from abnumber import Chain
from tqdm import tqdm

# ── 설정
INPUT_FILE  = "./data/preprocessing_data/agab_contrastive.csv"
OUTPUT_FILE = "./data/preprocessing_data/agab_parsed.csv"
FAIL_FILE   = "./data/preprocessing_data/agab_parsed_fail.csv"

SCHEME           = "imgt"
ASSIGN_GERMLINE  = True
MIN_CDR3_LEN     = 4
MAX_CDR3_LEN     = 30
VALID_FR4_PREFIX = ("WG", "FG")
STANDARD_AA      = set("ACDEFGHIKLMNPQRSTVWY")


# ── 파싱 함수
def process_sequence(row: dict) -> dict:
    seq_id          = row["sequence_id"]
    heavy_sequence  = str(row["heavy_sequence"]).strip().upper()
    antigen_sequence= row["antigen_sequence"]
    antigen_id      = row["antigen_id"]
    dataset         = row["dataset"]

    try:
        chain = Chain(heavy_sequence, scheme=SCHEME, assign_germline=ASSIGN_GERMLINE)

        return {
            "sequence_id"      : seq_id,
            "heavy_sequence"   : heavy_sequence,
            "antigen_sequence" : antigen_sequence,
            "antigen_id"       : antigen_id,
            "dataset"          : dataset,
            "v_gene"           : getattr(chain, "v_gene", None) or "N/A",
            "j_gene"           : getattr(chain, "j_gene", None) or "N/A",
            "fr1"              : chain.fr1_seq  or "",
            "cdr1"             : chain.cdr1_seq or "",
            "fr2"              : chain.fr2_seq  or "",
            "cdr2"             : chain.cdr2_seq or "",
            "fr3"              : chain.fr3_seq  or "",
            "cdr3"             : chain.cdr3_seq or "",
            "fr4"              : chain.fr4_seq  or "",
            "cdr3_len"         : len(chain.cdr3_seq or ""),
            "status"           : "success",
        }
    except Exception as e:
        return {
            "sequence_id"      : seq_id,
            "heavy_sequence"   : heavy_sequence,
            "antigen_sequence" : antigen_sequence,
            "antigen_id"       : antigen_id,
            "dataset"          : dataset,
            "v_gene": "N/A", "j_gene": "N/A",
            "fr1": "", "cdr1": "", "fr2": "", "cdr2": "",
            "fr3": "", "cdr3": "", "fr4": "", "cdr3_len": 0,
            "status": f"fail: {e}",
        }


# ── 검증 함수
def validate(row: pd.Series) -> pd.Series:
    heavy = str(row.get("heavy_sequence", "") or "")
    fr1   = str(row.get("fr1",  "") or "")
    cdr1  = str(row.get("cdr1", "") or "")
    fr2   = str(row.get("fr2",  "") or "")
    cdr2  = str(row.get("cdr2", "") or "")
    fr3   = str(row.get("fr3",  "") or "")
    cdr3  = str(row.get("cdr3", "") or "")
    fr4   = str(row.get("fr4",  "") or "")
    cdr3_len = len(cdr3)

    parse_ok        = str(row.get("status", "")).startswith("success")
    reconstruction  = (heavy == fr1+cdr1+fr2+cdr2+fr3+cdr3+fr4)
    fr3_ok          = fr3.endswith("C")
    fr4_ok          = fr4.startswith(VALID_FR4_PREFIX)
    cdr3_len_ok     = MIN_CDR3_LEN <= cdr3_len <= MAX_CDR3_LEN
    standard_aa_ok  = all(aa in STANDARD_AA for aa in heavy)

    is_valid = parse_ok and reconstruction and fr3_ok and fr4_ok and cdr3_len_ok and standard_aa_ok

    reasons = []
    if not parse_ok       : reasons.append("parse_failed")
    if not reconstruction : reasons.append("reconstruction_mismatch")
    if not fr3_ok         : reasons.append("fr3_not_end_C")
    if not fr4_ok         : reasons.append("fr4_invalid_start")
    if not cdr3_len_ok    : reasons.append(f"cdr3_len_invalid({cdr3_len})")
    if not standard_aa_ok : reasons.append("nonstandard_aa")

    return pd.Series({
        "is_valid"         : is_valid,
        "validation_reason": ";".join(reasons) if reasons else "valid",
    })


def main():
    start = time.time()
    num_cores = cpu_count()

    print(f"입력: {INPUT_FILE}")
    print(f"CPU: {num_cores}코어")

    df = pd.read_csv(INPUT_FILE)
    print(f"총 {len(df):,}건 로딩 완료\n")

    # ── 병렬 파싱
    records = df.to_dict("records")
    with Pool(num_cores) as pool:
        results = list(tqdm(
            pool.imap(process_sequence, records),
            total=len(records),
            desc="abNumber 파싱"
        ))

    result_df = pd.DataFrame(results)

    # ── 검증
    print("검증 중...")
    val_df    = result_df.apply(validate, axis=1)
    result_df = pd.concat([result_df, val_df], axis=1)

    # ── 분리 저장
    success_df = result_df[result_df["is_valid"]].drop(
        columns=["status", "is_valid", "validation_reason"]
    ).reset_index(drop=True)

    fail_df = result_df[~result_df["is_valid"]].reset_index(drop=True)

    success_df.to_csv(OUTPUT_FILE, index=False)
    fail_df.to_csv(FAIL_FILE, index=False)

    # ── 결과 출력
    elapsed = (time.time() - start) / 60
    print(f"\n{'='*50}")
    print(f"총 입력     : {len(df):,}건")
    print(f"✅ 유효     : {len(success_df):,}건")
    print(f"❌ 제외     : {len(fail_df):,}건")
    print(f"소요 시간   : {elapsed:.1f}분")
    print(f"\n제외 사유 분포:")
    print(fail_df["validation_reason"].value_counts().to_string())

    # ── 중복 제거 (같은 항원에서 동일 서열)
    before = len(success_df)
    success_df = success_df.drop_duplicates(subset=["heavy_sequence", "antigen_id"])
    print(f"\n중복 제거: {before - len(success_df):,}건 → 최종 {len(success_df):,}건")

    # ── 항원당 나노바디 2개 이상만 유지
    counts = success_df.groupby("antigen_id")["heavy_sequence"].nunique()
    valid_antigens = counts[counts >= 2].index
    success_df = success_df[success_df["antigen_id"].isin(valid_antigens)]
    print(f"항원 필터링 후: {len(success_df):,}건 | 항원 {success_df['antigen_id'].nunique()}개")

    success_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n💾 저장 완료: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

# null 있는 부분 NA 처리
# import pandas as pd
# data_dir = "./data/using_data"
# for fname in ["train.csv", "val.csv", "test.csv"]:
#     fpath = f"{data_dir}/{fname}"
#     df = pd.read_csv(fpath)

#     for col in ["fr1", "cdr1", "fr2", "cdr2"]:
#         df[col] = df[col].fillna("")

#     df.to_csv(fpath, index=False)
#     print(f"✅ {fname}: {len(df):,}건 저장 완료")
#     print(f"   null 잔존 확인: {df[['fr1','cdr1','fr2','cdr2']].isna().sum().sum()}건")

# 실행
# python abNumber/data_parsing.py
