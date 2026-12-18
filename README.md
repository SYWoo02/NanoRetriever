# NanoRetriever: 대조학습 기반 나노바디 특화 검색 모델

나노바디 서열을 벡터로 표현하고, 서열 특성을 공유하는 후보를 검색하기 위한 연구 코드와 실험 데이터입니다. INDI2 나노바디 데이터 큐레이션 코드, 검색 모델의 학습·평가 코드, 그리고 여러 서열 인코더 및 BLAST 비교 실험을 한 저장소에 정리했습니다.

> **논문**: 우서연, 후르노 히로요시, 허룡, 박치현, 「NanoRetriever: 대조학습 기반 나노바디 특화 검색 모델」, 한국컴퓨터종합학술대회(KCC), 2026. [DBpia에서 논문 보기](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12929836)

## 연구 개요

나노바디는 단일 도메인 항체의 가변 영역인 VHH로 구성됩니다. 이 프로젝트는 나노바디 서열을 검색 가능한 임베딩으로 만들고, 유사한 서열 특성을 가진 후보를 상위에 배치하는 방법을 실험합니다. 저장소에 포함된 학습 코드에서는 V 유전자, J 유전자, CDR3 길이를 결합한 `pos_key`를 양성 쌍의 기준으로 사용하며, 대조학습으로 표현을 학습합니다.

비교 실험에는 사전학습 인코더만 사용한 nanoBERT·ESM-2·AbLang2, 대조학습을 적용한 ESM-2·AbLang2, 그리고 BLAST가 포함됩니다. 검색 성능은 코드에서 Recall@1/5/10과 MRR 등으로 계산합니다. 결과를 해석할 때는 평가 질의와 참조 집합이 같은지 확인해야 합니다.

## 저장소 구성

```text
NanoRetriever/
├── README.md
├── DATA_MANIFEST.md                 # 포함·제외 데이터와 대용량 파일 목록
├── data_curation/                  # INDI2 VHH 데이터 큐레이션
│   ├── abnumber/                   # 서열 영역 및 germline 파싱
│   ├── preprocessing/              # 원천 데이터 정리와 분포 확인
│   └── data_split/                 # 학습·검증·시험 분할
└── retrieval_models/
    ├── abNumber/                   # 항원–항체 서열 파싱
    ├── data/
    │   ├── preprocessing_data/     # 중간 전처리 데이터
    │   └── using_data/             # 실제 학습·평가 CSV
    ├── train_test/
    │   ├── split.py                # 항원 단위 데이터 분할
    │   ├── train/                  # nanoBERT 기반 학습 변형
    │   └── test/                   # 검색 성능 평가
    └── experiment/
        ├── nanoBERT_only.py
        ├── esm-2_only.py
        ├── ablang-2_only.py
        ├── esm-2_CL.py             # ESM-2 대조학습
        ├── ablang-2_CL.py          # AbLang2 대조학습
        ├── blast/                  # BLAST 비교 실험
        └── t-sne/                  # 임베딩 시각화
```

## 데이터

`retrieval_models/data/using_data/`에는 다음 파일이 포함됩니다.

| 파일 | 용도 |
| --- | --- |
| `train.csv` | 모델 학습과 검색 참조 집합 |
| `val.csv` | 모델 선택을 위한 검증 질의; 최종 시험에서는 참조 집합에도 사용 |
| `test.csv` | 최종 시험 질의 |
| `test_common.csv` | BLAST와 비교할 때 사용한 공통 시험 부분집합 |

`retrieval_models/data/preprocessing_data/`에는 추출, 필터링, 파싱 과정의 CSV가 있습니다. `train_test/split.py`는 항원 ID를 기준으로 학습·검증·시험 데이터를 나누며, 저장된 CSV에는 `pos_key`가 들어 있습니다.

INDI2 큐레이션 결과와 분할 CSV는 파일당 수백 MB에서 수 GB이므로 현재 Git 저장소에는 넣지 않았습니다. 해당 파일의 원래 경로와 크기는 [DATA_MANIFEST.md](DATA_MANIFEST.md)에 정리했습니다. 데이터 재배포 조건과 별도 배포 위치를 확정한 뒤 공개할 예정입니다.

## 실행 방법

스크립트의 데이터 경로는 대부분 **`retrieval_models/`을 현재 작업 디렉터리로 가정**합니다.

```bash
cd retrieval_models
python train_test/train/train3.py
python train_test/test/test.py
python experiment/nanoBERT_only.py
python experiment/esm-2_only.py
python experiment/ablang-2_only.py
```

위 명령은 주요 진입점 예시입니다. `train.py`, `train2.py`, `train3.py`는 서로 다른 학습 실험 버전이므로 사용 목적과 설정을 확인한 뒤 선택해야 합니다. 비교 실험의 대조학습 평가 스크립트는 해당 모델의 체크포인트가 필요합니다. 이 저장소에는 **학습된 가중치를 포함하지 않습니다**.

코드에서 사용하는 주요 Python 패키지는 PyTorch, Transformers, NumPy, pandas, FAISS, scikit-learn, AbLang2, AbNumber, tqdm입니다. 정확한 패키지 버전과 실행 환경은 아직 고정하지 않았으며, 사전학습 인코더 다운로드와 학습에는 별도의 저장 공간 및 연산 자원이 필요합니다.

## 재현 및 공개 범위

- 이 저장소에는 모델 코드, 비교 실험 코드, 사용한 소규모 학습·평가 데이터, BLAST 입력·결과 및 시각화 자료가 있습니다.
- 모델 체크포인트, 임베딩 캐시, 가상환경, 대용량 INDI2 데이터는 제외했습니다.
- 논문 수치 결과를 README에 옮기기 전에는 원문과 실험 로그를 대조해야 합니다. 현재 README는 코드에서 확인되는 평가 방법만 설명합니다.
- 데이터 출처와 재배포 권한, 정확한 의존성 버전, 각 모델 변형의 최종 설정은 공개 전에 추가 확인이 필요합니다.

## 인용

이 연구를 참고한다면 위의 [논문 페이지](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12929836)를 인용해 주세요.
