"""
improved_abnumber_indi2.py

- abnumber 라이브러리를 사용하여 나노바디 서열을 파싱하고,
  V/J germline과 각 영역 서열을 추출합니다.
- Chain 객체의 frX_seq, cdrX_seq 속성을 이용해 OrderedDict 대신
  깔끔한 문자열 서열을 출력합니다:contentReference[oaicite:2]{index=2}:contentReference[oaicite:3]{index=3}.
- 첫 번째 청크만 실행하는 테스트 모드이며, 전체 실행하려면 break 구문을 제거하고
  Parquet 저장 부분을 활성화하면 됩니다.
"""

import os
import time
from multiprocessing import Pool, cpu_count
import pandas as pd
from abnumber import Chain
import tqdm

# =========================
# 환경 설정
# =========================

INPUT_FILE = './data/Raw/raw_indi2_nanobody_sequences.csv'
OUTPUT_DIR = './abnumber/indi2_parsed'

SUCCESS_FILE = os.path.join(OUTPUT_DIR, 'parsed_indi2_success.csv')
FAIL_FILE = os.path.join(OUTPUT_DIR, 'parsed_indi2_fail.csv')

CHUNK_SIZE = 50_000  # 메모리 상황에 따라 조절
SCHEME = 'imgt'

# germline 정보가 꼭 필요할 때만 True
ASSIGN_GERMLINE = True

# 검증 기준
MIN_CDR3_LEN = 4
MAX_CDR3_LEN = 30
VALID_FR4_PREFIXES = ('WG', 'FG')

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# 유틸 함수
# =========================

def extract_region(chain: Chain, attr_name: str) -> str:
    """Chain 객체에서 영역 서열을 안전하게 추출."""
    seq = getattr(chain, attr_name, None)
    return str(seq) if seq else "N/A"

def process_sequence(row: dict) -> dict:
    """단일 서열을 파싱하여 영역 정보를 반환."""
    seq_id = row['sequence_id']
    sequence = str(row['primary_sequence']).strip().upper()

    try:
        chain = Chain(
            sequence,
            scheme=SCHEME,
            assign_germline=ASSIGN_GERMLINE
        )

        v_gene = getattr(chain, 'v_gene', None) or 'N/A'
        j_gene = getattr(chain, 'j_gene', None) or 'N/A'

        return {
            'sequence_id': seq_id,
            'full_sequence': sequence,
            'v_gene': v_gene,
            'j_gene': j_gene,
            'fr1': extract_region(chain, 'fr1_seq'),
            'cdr1': extract_region(chain, 'cdr1_seq'),
            'fr2': extract_region(chain, 'fr2_seq'),
            'cdr2': extract_region(chain, 'cdr2_seq'),
            'fr3': extract_region(chain, 'fr3_seq'),
            'cdr3': extract_region(chain, 'cdr3_seq'),
            'fr4': extract_region(chain, 'fr4_seq'),
            'status': 'success_abnumber'
        }
    except Exception as e:
        return {
            'sequence_id': seq_id,
            'full_sequence': sequence,
            'v_gene': 'N/A',
            'j_gene': 'N/A',
            'fr1': '',
            'cdr1': '',
            'fr2': '',
            'cdr2': '',
            'fr3': '',
            'cdr3': '',
            'fr4': '',
            'status': f'fail_parse: {str(e)}'
        }
    
def validate_parsing(row: pd.Series) -> pd.Series:
    """
    파싱 결과 검증:
    1) full_sequence == fr1+cdr1+fr2+cdr2+fr3+cdr3+fr4
    2) fr3가 C로 끝나는지
    3) fr4가 WG/FG로 시작하는지
    4) cdr3 길이가 적절한지
    """
    full_seq = str(row.get('full_sequence', '') or '')
    fr1 = str(row.get('fr1', '') or '')
    cdr1 = str(row.get('cdr1', '') or '')
    fr2 = str(row.get('fr2', '') or '')
    cdr2 = str(row.get('cdr2', '') or '')
    fr3 = str(row.get('fr3', '') or '')
    cdr3 = str(row.get('cdr3', '') or '')
    fr4 = str(row.get('fr4', '') or '')

    reconstructed = fr1 + cdr1 + fr2 + cdr2 + fr3 + cdr3 + fr4
    reconstruction_match = (full_seq == reconstructed)

    fr3_endswith_c = fr3.endswith('C')
    fr4_starts_valid = fr4.startswith(VALID_FR4_PREFIXES)
    cdr3_len = len(cdr3)
    cdr3_len_valid = MIN_CDR3_LEN <= cdr3_len <= MAX_CDR3_LEN

    # 파싱 자체 실패면 무조건 검증 실패
    parse_success = str(row.get('status', '')).startswith('success_abnumber')

    is_valid = (
        parse_success and
        reconstruction_match and
        fr3_endswith_c and
        fr4_starts_valid and
        cdr3_len_valid
    )

    reasons = []
    if not parse_success:
        reasons.append('parse_failed')
    if parse_success and not reconstruction_match:
        reasons.append('reconstruction_mismatch')
    if parse_success and not fr3_endswith_c:
        reasons.append('fr3_not_end_C')
    if parse_success and not fr4_starts_valid:
        reasons.append('fr4_invalid_start')
    if parse_success and not cdr3_len_valid:
        reasons.append(f'cdr3_len_out_of_range({cdr3_len})')

    return pd.Series({
        'reconstruction_match': reconstruction_match,
        'fr3_endswith_c': fr3_endswith_c,
        'fr4_starts_valid': fr4_starts_valid,
        'cdr3_len': cdr3_len,
        'cdr3_len_valid': cdr3_len_valid,
        'is_valid': is_valid,
        'validation_reason': ';'.join(reasons) if reasons else 'valid'
    })


def append_to_csv(df: pd.DataFrame, filepath: str):
    """CSV append 저장."""
    if df.empty:
        return

    file_exists = os.path.exists(filepath)
    df.to_csv(
        filepath,
        mode='a',
        header=not file_exists,
        index=False,
        encoding='utf-8-sig'
    )

# =========================
# 메인 함수
# =========================
def main():
    """청크 단위로 입력 파일을 읽어 병렬 파싱."""
    start_time = time.time()
    num_cores = cpu_count()

    print("\n" + "=" * 80)
    print("--- INDI2 nanobody parsing started ---")
    print(f"Input file      : {INPUT_FILE}")
    print(f"Output dir      : {OUTPUT_DIR}")
    print(f"Success file    : {SUCCESS_FILE}")
    print(f"Fail file       : {FAIL_FILE}")
    print(f"Chunk size      : {CHUNK_SIZE}")
    print(f"CPU cores       : {num_cores}")
    print(f"Scheme          : {SCHEME}")
    print(f"Assign germline : {ASSIGN_GERMLINE}")
    print("=" * 80)

    # 기존 결과 파일 삭제 후 새로 시작
    for f in [SUCCESS_FILE, FAIL_FILE]:
        if os.path.exists(f):
            os.remove(f)

    reader = pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE,
        usecols=['sequence_id', 'primary_sequence']
    )

    total_rows = 0
    total_valid = 0
    total_invalid = 0
    chunk_idx = 0

    with Pool(num_cores) as pool:
        for chunk in tqdm.tqdm(reader, desc="Processing chunks"):
            chunk_start = time.time()

            records = chunk.to_dict('records')
            results = pool.map(process_sequence, records)
            result_df = pd.DataFrame(results)

            # 검증 수행
            validation_df = result_df.apply(validate_parsing, axis=1)
            result_df = pd.concat([result_df, validation_df], axis=1)

            # 통과/실패 분리
            success_df = result_df[result_df['is_valid']].copy()
            fail_df = result_df[~result_df['is_valid']].copy()

            # 저장
            append_to_csv(success_df, SUCCESS_FILE)
            append_to_csv(fail_df, FAIL_FILE)

            # 집계
            chunk_total = len(result_df)
            chunk_valid = len(success_df)
            chunk_invalid = len(fail_df)

            total_rows += chunk_total
            total_valid += chunk_valid
            total_invalid += chunk_invalid

            # 터미널 출력: 상위 10개 성공 파싱 결과
            print("\n" + "=" * 80)
            print(f"[Chunk {chunk_idx}]")
            print(f"Rows processed   : {chunk_total}")
            print(f"Valid parsed     : {chunk_valid}")
            print(f"Invalid / failed : {chunk_invalid}")
            print(f"Elapsed (chunk)  : {(time.time() - chunk_start):.2f} sec")
            print("-" * 80)

            if not success_df.empty:
                print("[Top 10 validated parsed sequences]")
                preview_cols = [
                    'sequence_id', 'full_sequence',
                    'fr1', 'cdr1', 'fr2', 'cdr2', 'fr3', 'cdr3', 'fr4'
                ]
                print(success_df[preview_cols].head(10).to_string(index=False))
            else:
                print("[Top 10 validated parsed sequences]")
                print("No validated sequences in this chunk.")

            if not fail_df.empty:
                print("\n[Top 10 failed / invalid sequences]")
                fail_preview_cols = [
                    'sequence_id', 'status', 'validation_reason',
                    'full_sequence', 'fr3', 'cdr3', 'fr4'
                ]
                print(fail_df[fail_preview_cols].head(10).to_string(index=False))

            print("=" * 80)

            chunk_idx += 1

    elapsed_minutes = (time.time() - start_time) / 60

    print("\n" + "=" * 80)
    print("--- Parsing finished ---")
    print(f"Total processed rows : {total_rows:,}")
    print(f"Total valid rows     : {total_valid:,}")
    print(f"Total invalid rows   : {total_invalid:,}")
    print(f"Success CSV          : {SUCCESS_FILE}")
    print(f"Fail CSV             : {FAIL_FILE}")
    print(f"Total elapsed time   : {elapsed_minutes:.2f} min")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()