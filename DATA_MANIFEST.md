# Data manifest

## Included datasets

`retrieval_models/data/using_data/` contains `train.csv`, `val.csv`, `test.csv`, and `test_common.csv` (about 15 MB total). These are the direct inputs to the training and most evaluation scripts.

`retrieval_models/data/preprocessing_data/` contains `agab_extracted.csv`, `agab_contrastive.csv`, `agab_filtered.csv`, `agab_parsed.csv`, and `agab_parsed_fail.csv` (about 189 MB total). No individual file exceeds 100 MB.

## INDI2 data retained locally for external distribution

Paths below are relative to the original `/root/KCC/nano-retriever/` folder. They were not copied into this Git draft.

| Path | Approximate size | Role |
| --- | ---: | --- |
| `data/Raw/raw_indi2_nanobody_sequences.csv` | 5.2 GB | Input source data |
| `parsed_results/parsed_indi2_success.csv` | 3.6 GB | Successful sequence parsing |
| `parsed_results/parsed_indi2_fail.csv` | 0.7 GB | Parsing failures |
| `data/INDI2_VHH/INDI2_nanobody_sequences.csv` | 3.9 GB | Curated VHH dataset |
| `data/INDI2_VHH/parsed_indi2_vhh_candidates.csv` | 3.9 GB | Curated candidate table |
| `data/INDI2_VHH/train.csv` | 3.2 GB | INDI2 training split |
| `data/INDI2_VHH/validation.csv` | 0.4 GB | INDI2 validation split |
| `data/INDI2_VHH/test.csv` | 0.4 GB | INDI2 test split |

`INDI2_nanobody_sequences.csv` and `parsed_indi2_vhh_candidates.csv` are byte-for-byte identical (`cmp` verified). Distribute only one copy. The `train_sequences.parquet` file is a derived training cache and is excluded.

Model checkpoints, pretrained encoder caches, embeddings, and generated BLAST databases are excluded. Included BLAST FASTA and text result files are experiment inputs and outputs, not weights.
