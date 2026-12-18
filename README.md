# NanoRetriever: 대조학습 기반 나노바디 특화 검색 모델

나노바디 서열을 벡터로 표현하고, 서열 특성을 공유하는 후보를 검색하기 위한 연구 코드와 실험 데이터입니다. 논문에 사용한 INDI2 `agab` 데이터 기반 학습·평가 코드와 비교 실험, 별도의 INDI2 VHH 큐레이션 코드를 한 저장소에 정리했습니다.

> **논문**: 우서연, 후루노 히로요시, 허룡, 박치현, 「NanoRetriever: 대조학습 기반 나노바디 특화 검색 모델」, 한국컴퓨터종합학술대회(KCC), 2026. [DBpia에서 논문 보기](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12929836)

## 연구 개요

나노바디는 단일 도메인 항체의 가변 영역인 VHH로 구성됩니다. 기존의 서열 정렬 기반 검색은 국소적인 서열 유사성에 주로 의존합니다. 논문은 나노바디 특화 언어 모델인 **nanoBERT**를 기반 인코더로 사용하고, 검색에 적합한 임베딩 공간을 만들기 위해 지도 대조학습(Supervised Contrastive Learning, SupCon)을 적용한 **NanoRetriever**를 제안합니다.

양성 쌍은 V 유전자, J 유전자, CDR3 길이가 모두 같은 나노바디, 즉 `pos_key = v_gene | j_gene | cdr3_len`이 같은 쌍으로 정의합니다. 같은 배치에서 `pos_key`가 다른 서열은 음성 샘플로 사용합니다. 이 기준은 서열의 구조적 특성을 간접적으로 반영하며, **동일 항원 결합이나 기능적 유사성을 보장하는 기준은 아닙니다**.

모델은 전체 서열과 CDR3 서열을 각각 nanoBERT로 인코딩한 512차원 벡터, CDR3 길이의 32차원 임베딩을 결합합니다. Fusion Layer와 Projection Head를 통과한 뒤 L2 정규화된 **128차원 검색 벡터**를 출력합니다. 논문 설정에서는 배치마다 32개 `pos_key`에서 각각 2개 서열을 뽑고, 온도 0.1의 SupCon 손실로 30 epoch 학습합니다.

비교 실험에는 사전학습 인코더만 사용한 nanoBERT·ESM-2·AbLang2, 대조학습을 적용한 세 인코더, 그리고 BLAST가 포함됩니다.

## 논문 데이터와 평가

논문은 INDI2의 `agab` 서브소스(`patents`와 `literature`)에서 수집한 나노바디–항원 결합 데이터를 사용합니다. 원본 **42,210개** 서열을 IMGT 방식으로 파싱·검증하고 중복을 제거하여 **15,941개 서열, 496개 항원**을 확보했습니다. 항원 단위로 분할해 학습 14,474개(396개 항원), 검증 687개(50개 항원), 시험 780개(50개 항원)를 사용했습니다.

최종 평가는 학습+검증 **15,161개**를 참조 집합으로 두고, 시험 데이터 중 같은 `pos_key`가 참조 집합에 존재하는 **737개**를 질의로 사용합니다. 임베딩 검색은 FAISS `IndexFlatIP` 기반 코사인 유사도를 사용하며, 상위 k개 안에 같은 `pos_key`가 있는지로 Recall@1/5/10과 MRR을 계산합니다. 아래 수치는 첨부된 최종 논문의 **표 1 (n=737)**에서 옮겼습니다.

| 모델 | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| BLAST | 0.5278 | 0.6635 | 0.7354 | 0.5822 |
| ESM-2 only | 0.4790 | 0.5875 | 0.6662 | 0.5290 |
| ESM-2 + CL | **0.9308** | 0.9566 | 0.9647 | 0.9416 |
| AbLang-2 only | 0.4776 | 0.5617 | 0.6364 | 0.5154 |
| AbLang-2 + CL | 0.6581 | 0.8426 | 0.8806 | 0.7342 |
| nanoBERT only | 0.4681 | 0.5780 | 0.6608 | 0.5186 |
| NanoRetriever | 0.9294 | **0.9674** | **0.9688** | **0.9444** |

NanoRetriever는 BLAST보다 Recall@1이 **40.2%p** 높았습니다. Recall@1 최고값은 ESM-2 + CL이며, NanoRetriever는 Recall@5, Recall@10, MRR에서 가장 높았습니다. 대조학습 적용 전후를 비교하면 세 기반 인코더 모두에서 성능이 높아졌습니다.

## 메인 모델 코드

**논문에서 제안한 nanoBERT + `pos_key` 기반 지도 대조학습 모델의 학습 진입점은 [`retrieval_models/train_test/train/train_nano_retriever.py`](retrieval_models/train_test/train/train_nano_retriever.py)입니다.** 이 파일에 nanoBERT 인코더를 사용하는 `NanoRetriever` 클래스, `pos_key`별 균형 배치 샘플러, `SupConLoss`, 학습·검증·최종 시험 평가가 들어 있습니다. 기본 설정은 논문의 32개 `pos_key` × 각 2개 서열, 온도 0.1, 30 epoch와 일치합니다.

| 파일 | 역할 |
| --- | --- |
| [`train_nano_retriever.py`](retrieval_models/train_test/train/train_nano_retriever.py) | **논문 메인 모델**: V 유전자·J 유전자·CDR3 길이의 `pos_key`로 양성 쌍을 정하는 nanoBERT + SupCon 학습 |
| [`evaluate_nano_retriever.py`](retrieval_models/train_test/test/evaluate_nano_retriever.py) | 메인 모델이 저장하는 `best_model_poskey.pt`를 불러와 별도로 평가하는 스크립트 |
| [`train_antigen_supcon.py`](retrieval_models/train_test/train/train_antigen_supcon.py) | 항원 ID를 양성 기준으로 사용하는 이전 학습 변형 |
| [`train_hard_aware.py`](retrieval_models/train_test/train/train_hard_aware.py) | hard-aware SupCon 및 triplet 보조 손실을 사용하는 별도 실험 변형 |

`best_model_poskey.pt`는 학습 후 생성되는 체크포인트이며 이 저장소에는 포함하지 않습니다. 따라서 `evaluate_nano_retriever.py`를 실행하려면 먼저 메인 모델을 학습하거나 체크포인트를 별도로 준비해야 합니다.

### 평가 파일 구분

`train_nano_retriever.py`는 학습이 끝나면 선택된 체크포인트로 최종 시험 평가까지 수행합니다. `test/evaluate_nano_retriever.py`는 저장된 체크포인트를 다시 불러와 **독립적으로** 평가할 때 사용합니다. 두 경로 모두 `retrieval_models/data/using_data/`의 `test.csv`를 질의로, `train.csv`와 `val.csv`를 참조 집합으로 사용하고 `pos_key` 기준 Recall@k·MRR을 계산합니다.

원본 작업 폴더의 `nano-retriever/test/test_pairbank_nano_retrieval_idx.py`와 `test_pairbank_nano_retrieval_idx2.py`는 **별도 INDI2 VHH pair-bank 실험**에 속합니다. 두 파일은 `best_nanoBERT_pairbank_idx.pt`와 대용량 `data/INDI2_VHH/` 파일을 사용하며, `pos_key` 외에 `family_key`, strict/soft 기준도 평가합니다. 첫 파일은 test 질의에 validation만 참조하고, 둘째 파일은 train+validation을 참조하며 기본 설정에서 5만 건 부분집합을 사용합니다. 이들은 논문 표 1의 NanoRetriever 평가 파일이 아니므로 이 공개본에는 포함하지 않았습니다.

## 저장소 구성

```text
NanoRetriever/
├── README.md
├── DATA_MANIFEST.md                 # 포함·제외 데이터와 대용량 파일 목록
├── data_curation/                  # 별도 INDI2 VHH 데이터 큐레이션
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
    │   ├── train/                  # 메인 모델 및 두 학습 변형
    │   └── test/                   # 메인 모델 체크포인트 평가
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

`retrieval_models/data/preprocessing_data/`에는 논문에 사용한 INDI2 `agab` 데이터의 추출, 필터링, 파싱 과정 CSV가 있습니다. `train_test/split.py`는 항원 ID를 기준으로 학습·검증·시험 데이터를 나누며, 저장된 CSV에는 `pos_key`가 들어 있습니다.

`data_curation/`의 별도 INDI2 VHH 큐레이션 결과와 분할 CSV는 파일당 수백 MB에서 수 GB이므로 현재 Git 저장소에는 넣지 않았습니다. 해당 파일의 원래 경로와 크기는 [DATA_MANIFEST.md](DATA_MANIFEST.md)에 정리했습니다. 이 폴더의 데이터는 위 논문 표 1의 737개 질의 실험 데이터와 구분됩니다.

## 실행 방법

스크립트의 데이터 경로는 대부분 **`retrieval_models/`을 현재 작업 디렉터리로 가정**합니다.

```bash
cd retrieval_models
python train_test/train/train_nano_retriever.py
python train_test/test/evaluate_nano_retriever.py
python experiment/nanoBERT_only.py
python experiment/esm-2_only.py
python experiment/ablang-2_only.py
```

위 명령은 주요 진입점 예시입니다. 논문 메인 모델은 `train_nano_retriever.py`로 학습합니다. `train_antigen_supcon.py`와 `train_hard_aware.py`는 별도 학습 변형이며, 비교 실험의 대조학습 평가 스크립트는 각각 해당 모델의 체크포인트가 필요합니다. 이 저장소에는 **학습된 가중치를 포함하지 않습니다**.

코드에서 사용하는 주요 Python 패키지는 PyTorch, Transformers, NumPy, pandas, FAISS, scikit-learn, AbLang2, AbNumber, tqdm입니다. 정확한 패키지 버전과 실행 환경은 아직 고정하지 않았으며, 사전학습 인코더 다운로드와 학습에는 별도의 저장 공간 및 연산 자원이 필요합니다.

## 재현 및 공개 범위

- 이 저장소에는 모델 코드, 비교 실험 코드, 사용한 소규모 학습·평가 데이터, BLAST 입력·결과 및 시각화 자료가 있습니다.
- 모델 체크포인트, 임베딩 캐시, 가상환경, 대용량 INDI2 데이터는 제외했습니다.
- 위 성능 수치는 첨부된 최종 논문 표 1의 값입니다. 저장소의 스크립트를 이 환경에서 재실행해 얻은 값은 아닙니다.
- `pos_key`가 동일하다는 사실은 실제 결합 표적이나 기능이 동일함을 직접 증명하지 않습니다. 논문은 CDR3 서열 동일성과 결합 친화도 정보를 향후 양성 기준에 반영할 계획을 제시합니다.
- 데이터 출처와 재배포 권한, 정확한 의존성 버전, 각 모델 변형의 최종 설정은 공개 전에 추가 확인이 필요합니다.

## 인용

이 연구를 참고한다면 위의 [논문 페이지](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12929836)를 인용해 주세요.
