# 학습용 데이터셋 : INDI2_nanobody_sequences.csv

import pandas as pd
from sklearn.model_selection import train_test_split

#==========================
# 데이터 분할 (Train, Validation, Test)
#==========================

# 데이터 로드
chunk_size = 50_000
data = pd.read_csv("./data/INDI2_VHH/INDI2_nanobody_sequences.csv",chunksize=chunk_size)

# 데이터 분할
train_data = []
val_data = []
test_data = []
total_rows = 0  # 전체 데이터의 총 행 수
train_rows = 0  # 학습용 데이터의 총 행 수
val_rows = 0    # 검증용 데이터의 총 행 수
test_rows = 0   # 테스트용 데이터의 총 행 수

for chunk in data:
    
    train_chunk, temp_chunk = train_test_split(chunk, test_size=0.2, random_state=42)
    val_chunk, test_chunk = train_test_split(temp_chunk, test_size=0.5, random_state=42)
    
    train_data.append(train_chunk)
    val_data.append(val_chunk)
    test_data.append(test_chunk)

    total_rows += len(chunk)  # 청크 크기를 더해 전체 데이터의 행 수를 계산

    # 각 데이터셋의 행 수를 누적합산
    train_rows += len(train_chunk)
    val_rows += len(val_chunk)
    test_rows += len(test_chunk)

# 분할된 데이터 저장
pd.concat(train_data).to_csv("./data/INDI2_VHH/train.csv", index=False)
pd.concat(val_data).to_csv("./data/INDI2_VHH/validation.csv", index=False)
pd.concat(test_data).to_csv("./data/INDI2_VHH/test.csv", index=False)
print("데이터 분할이 완료되었습니다. Train, Validation, Test 파일이 각각 저장되었습니다.")

# 데이터 분할 완료 메시지
print(f"전체 데이터 크기: {total_rows}")
print(f"학습용 데이터 크기: {train_rows}")
print(f"검증용 데이터 크기: {val_rows}")
print(f"테스트용 데이터 크기: {test_rows}")