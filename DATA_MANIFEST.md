# 데이터 목록과 출처

## 이 저장소에 포함된 데이터

| 위치 | 내용 | 대략적인 크기 |
| --- | --- | ---: |
| `retrieval_models/data/using_data/` | `train.csv`, `val.csv`, `test.csv`, `test_common.csv`: 논문 모델의 학습·평가 입력 | 15 MB |
| `retrieval_models/data/preprocessing_data/` | `agab_extracted.csv`, `agab_contrastive.csv`, `agab_filtered.csv`, `agab_parsed.csv`, `agab_parsed_fail.csv`: INDI2 AgAb 데이터의 중간 처리 결과 | 189 MB |

논문 실험 데이터는 NaturalAntibody의 [INDI2 데이터베이스](https://www.naturalantibody.com/indi2/) 중 항원 특이 항체(AgAb) 자료의 `patents`·`literature` 서브소스를 바탕으로 합니다. 공개 CSV는 이 원천 자료를 추출·필터링·파싱·분할한 결과입니다. 원천 데이터가 필요하면 INDI2 공식 페이지의 다운로드 안내에서 해당 자료를 확인하세요. 원천 데이터의 버전 및 공개 CSV를 동일하게 재생성하는 전체 절차는 현재 기록되어 있지 않습니다.

## 저장소에서 제외한 별도 INDI2 VHH 큐레이션 데이터

아래 경로는 **원래 연구 작업 폴더를 기준으로 한 상대 경로**입니다. GitHub 저장소에서 제공되는 파일이나 다운로드 주소가 아닙니다. 이 데이터는 위 논문 평가용 AgAb 데이터와 별개입니다.

| 원래 상대 경로 | 대략적인 크기 | 역할 |
| --- | ---: | --- |
| `data/Raw/raw_indi2_nanobody_sequences.csv` | 5.2 GB | 원천 입력 |
| `parsed_results/parsed_indi2_success.csv` | 3.6 GB | 파싱 성공 서열 |
| `parsed_results/parsed_indi2_fail.csv` | 0.7 GB | 파싱 실패 서열 |
| `data/INDI2_VHH/INDI2_nanobody_sequences.csv` | 3.9 GB | 큐레이션한 VHH 데이터 |
| `data/INDI2_VHH/parsed_indi2_vhh_candidates.csv` | 3.9 GB | VHH 후보 테이블 |
| `data/INDI2_VHH/train.csv` | 3.2 GB | 학습 분할 |
| `data/INDI2_VHH/validation.csv` | 0.4 GB | 검증 분할 |
| `data/INDI2_VHH/test.csv` | 0.4 GB | 시험 분할 |

원천 자료는 [INDI2 공식 페이지](https://www.naturalantibody.com/indi2/)에서 제공하는 다운로드 안내를 이용해야 합니다. 이 저장소의 `data_curation/` 스크립트는 로컬에 원천 CSV가 준비되어 있다고 가정하며, INDI2 배포 파일을 해당 CSV로 바꾸는 변환 절차는 포함하지 않습니다. `build_plabdab_vhh_testset.py`에 필요한 별도의 `vhh_sequences.csv`는 [PLAbDab-nano의 VHH 다운로드](https://opig.stats.ox.ac.uk/webapps/plabdab-nano/)에서 얻을 수 있습니다.

`INDI2_nanobody_sequences.csv`와 `parsed_indi2_vhh_candidates.csv`는 원래 작업 폴더에서 바이트 단위로 동일함을 확인한 파일입니다. `train_sequences.parquet`는 파생 학습 캐시로 제외했습니다. 모델 체크포인트, 사전학습 인코더 캐시, 임베딩, 생성된 BLAST 데이터베이스도 포함하지 않습니다.

## 이용 조건

INDI2 공식 페이지는 비상업적 기관의 비상업적 연구 이용을 무료로 안내하며 상업적 이용은 별도 문의를 요구합니다. 원천 자료와 이 저장소의 파생 CSV를 이용하거나 재배포하기 전에는 [제공자의 최신 조건](https://www.naturalantibody.com/indi2/)을 확인하세요. 이 저장소는 파생 CSV에 대한 별도의 재배포 허가를 부여하지 않습니다.
