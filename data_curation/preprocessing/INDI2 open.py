"""
check_unique_large_csv.py

3.4GB CSV에서 컬럼별 unique 값을 안전하게 확인
"""

import pandas as pd
from tqdm import tqdm

INPUT_FILE = "./parsed_results/parsed_indi2_success.csv"

# 확인할 컬럼
TARGET_COLUMNS = ["v_gene", "cdr3_len"]

CHUNK_SIZE = 100_000  # 상황에 따라 50k~200k 조절 가능

def main():
    print("=" * 60)
    print("Start checking unique values (chunk-based)")
    print(f"File: {INPUT_FILE}")
    print("=" * 60)

    # 컬럼별 unique 저장용 set
    unique_dict = {col: set() for col in TARGET_COLUMNS}

    total_rows = 0
    chunk_idx = 0

    reader = pd.read_csv(
        INPUT_FILE,
        usecols=TARGET_COLUMNS,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk in tqdm(reader, desc="Processing chunks"):
        total_rows += len(chunk)

        for col in TARGET_COLUMNS:
            if col not in chunk.columns:
                continue

            # NaN 제거 후 set 업데이트
            values = chunk[col].dropna().unique()
            unique_dict[col].update(values)

        if chunk_idx % 10 == 0:
            print(f"\n[Chunk {chunk_idx}] total_rows={total_rows:,}")

        chunk_idx += 1

    print("\n" + "=" * 60)
    print("Finished")
    print(f"Total rows processed: {total_rows:,}")
    print("=" * 60)

    # 결과 출력
    for col in TARGET_COLUMNS:
        values = list(unique_dict[col])

        # 정렬 시도 (숫자면 숫자 정렬)
        try:
            values = sorted(values)
        except:
            values = sorted(values, key=str)

        print(f"\n[{col}] unique count = {len(values)}")
        print(values[:20], "... (앞부분)")
        print(values[-20:], "... (뒷부분)")

if __name__ == "__main__":
    main()

# 결과
# ============================================================
# Start checking unique values (chunk-based)
# File: ./parsed_results/parsed_indi2_success.csv
# ============================================================
# Processing chunks: 0it [00:00, ?it/s]
# [Chunk 0] total_rows=100,000
# Processing chunks: 9it [00:01,  9.20it/s]
# [Chunk 10] total_rows=1,100,000
# Processing chunks: 20it [00:02,  9.21it/s]
# [Chunk 20] total_rows=2,100,000
# Processing chunks: 30it [00:03,  9.59it/s]
# [Chunk 30] total_rows=3,100,000
# Processing chunks: 40it [00:04,  8.38it/s]
# [Chunk 40] total_rows=4,100,000
# Processing chunks: 50it [00:05,  9.05it/s]
# [Chunk 50] total_rows=5,100,000
# Processing chunks: 60it [00:06,  9.00it/s]
# [Chunk 60] total_rows=6,100,000
# Processing chunks: 70it [00:07,  9.03it/s]
# [Chunk 70] total_rows=7,100,000
# Processing chunks: 80it [00:08,  8.82it/s]
# [Chunk 80] total_rows=8,100,000
# Processing chunks: 90it [00:09,  9.08it/s]
# [Chunk 90] total_rows=9,100,000
# Processing chunks: 100it [00:10,  9.09it/s]

# ============================================================
# Finished
# Total rows processed: 9,982,123
# ============================================================

# [v_gene] unique count = 241
# ['IGHV1-10*01', 'IGHV1-11*01', 'IGHV1-12*01', 'IGHV1-14*01', 'IGHV1-14*02', 'IGHV1-15*01', 'IGHV1-18*01', 'IGHV1-18-11*01', 'IGHV1-2*01', 'IGHV1-2*02', 'IGHV1-2*06', 'IGHV1-22*01', 'IGHV1-24*01', 'IGHV1-3*01', 'IGHV1-4*01', 'IGHV1-4*02', 'IGHV1-46*01', 'IGHV1-47-11*01', 'IGHV1-47-18*01', 'IGHV1-6
# *01'] ... (앞부분)                                                                                                                                                                                                                                                                                       ['IGLV2S9*01', 'IGLV3-19*01', 'IGLV3-2*01', 'IGLV3-25*01', 'IGLV3-25*02', 'IGLV3-34*01', 'IGLV3-36*02', 'IGLV3-5*01', 'IGLV3-9*01', 'IGLV3-9*02', 'IGLV3S16*01', 'IGLV4-97*01', 'IGLV5-69*01', 'IGLV6-112*01', 'IGLV6-57*02', 'IGLV7-43*01', 'IGLV7-46*01', 'IGLV8-125*01', 'IGLV8-38*01', 'IGLV8-61*01']
#  ... (뒷부분)                                                                                                                                                                                                                                                                                            
# [cdr3_len] unique count = 27
# [np.int64(4), np.int64(5), np.int64(6), np.int64(7), np.int64(8), np.int64(9), np.int64(10), np.int64(11), np.int64(12), np.int64(13), np.int64(14), np.int64(15), np.int64(16), np.int64(17), np.int64(18), np.int64(19), np.int64(20), np.int64(21), np.int64(22), np.int64(23)] ... (앞부분)
# [np.int64(11), np.int64(12), np.int64(13), np.int64(14), np.int64(15), np.int64(16), np.int64(17), np.int64(18), np.int64(19), np.int64(20), np.int64(21), np.int64(22), np.int64(23), np.int64(24), np.int64(25), np.int64(26), np.int64(27), np.int64(28), np.int64(29), np.int64(30)] ... (뒷부분)
