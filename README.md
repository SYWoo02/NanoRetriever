# Nanobody retrieval research

This repository draft brings together INDI2 VHH data curation in `data_curation/` and model training and comparison experiments in `retrieval_models/`. It contains no trained model weights.

## Contents

| Path | Purpose |
| --- | --- |
| `data_curation/abnumber/`, `preprocessing/`, `data_split/` | INDI2 and PLAbDab sequence parsing, VHH curation, distribution checks, and INDI2 train/validation/test splitting |
| `retrieval_models/abNumber/`, `agab_contrastive.py`, `train_test/split.py` | Antigen–antibody preprocessing and split generation |
| `retrieval_models/data/preprocessing_data/` | Intermediate antigen–antibody curation outputs |
| `retrieval_models/data/using_data/` | The actual train, validation, test and common-test CSVs used by the model and baseline scripts |
| `retrieval_models/train_test/train/`, `train_test/test/` | nanoBERT retrieval model training variants and evaluation |
| `retrieval_models/experiment/` | nanoBERT, ESM-2, AbLang2, contrastive-learning, BLAST and t-SNE comparisons |

The large INDI2 curation outputs are not in this Git draft. Their exact local source paths and sizes are listed in [DATA_MANIFEST.md](DATA_MANIFEST.md). Each is larger than GitHub's ordinary 100 MB per-file limit. Publication requires a separate data host or a configured Git LFS plan. The original files remain in the working directory.

## Data and evaluation

The model scripts read `data/using_data/train.csv`, `val.csv`, and `test.csv` relative to `retrieval_models/`. They define a positive key using V gene, J gene, and CDR3 length. Retrieval comparisons use test queries and train plus validation references, and report Recall@1/5/10 and MRR where implemented. `test_common.csv` is a BLAST-aligned common test subset; compare metrics only when the evaluation sets match.

The INDI2 curation scripts use paths relative to `data_curation/`. They expect source files under `data/Raw/` and write results to `parsed_results/` and `data/INDI2_VHH/`. These large inputs and outputs must be restored separately before rerunning that pipeline.

## Run layout

```bash
cd retrieval_models
python train_test/train/train3.py
python train_test/test/test.py
python experiment/nanoBERT_only.py
python experiment/esm-2_only.py
python experiment/ablang-2_only.py
```

The above are entry points, not a verified end-to-end recipe. Training downloads upstream pretrained encoders and requires a supported PyTorch setup. The scripts require packages including `torch`, `transformers`, `numpy`, `pandas`, `faiss`, `scikit-learn`, `ablang2`, `abnumber`, and `tqdm`; exact environment versions have not been recovered. Check each script's configuration and checkpoint path before running. Checkpoint-dependent evaluation scripts cannot run until corresponding weights are supplied separately or models are retrained.

## Release status

This is a local publication draft. Dataset provenance and redistribution rights, exact dependencies, model variant selection, and numerical comparison results require review before public release. No GitHub push has been performed.
