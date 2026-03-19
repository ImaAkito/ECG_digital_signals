# ECG Digital Signals

An ECG interpretation project focused on the current production-oriented pipeline:

- `ECGNetCodes`: a `1D CNN` backbone with an optional `Transformer` block
- unified ECG preprocessing for `WFDB` and uploaded user signals
- multi-label prediction of ECG diagnostic codes
- probability calibration with per-class temperature scaling
- Top-K diagnostic ranking
- explainability based on CAM/saliency-derived temporal intervals and lead importance
- FastAPI web application for interactive inference

This repository is intentionally curated to publish the current working model branch only. Legacy experimental branches and raw datasets are not included in the Git history.

## Included in this repository

- model code for the current `ECGNetCodes` pipeline
- training, calibration, inference, and explainability scripts for the current branch
- FastAPI web application
- the current model artifact package in `artifacts/ecgnet_codes_tf_topk`

## Not included

- raw and processed datasets under `data/`
- legacy model artifacts
- local logs, caches, and generated debugging outputs

## Current model package

The repository includes the current model artifact directory:

- `artifacts/ecgnet_codes_tf_topk/best.pt`
- `artifacts/ecgnet_codes_tf_topk/codes_subset.json`
- `artifacts/ecgnet_codes_tf_topk/class_stats.json`
- `artifacts/ecgnet_codes_tf_topk/calibration.json`

This package corresponds to the current `codes-oriented` model branch used by the web application.

## Data

The project was developed using the PTB-XL dataset. The dataset itself is not included in this repository.

- PTB-XL: [PhysioNet](https://physionet.org/content/ptb-xl/)

Please follow the dataset's own license and attribution requirements when downloading or redistributing the data.

## Install

```bash
pip install -r requirements.txt
```

## Prepare data

Example:

```bash
python -m src.scripts.prepare_dataset --help
```

## Train the current model

Example:

```bash
python -m src.scripts.train_codes --help
```

## Calibrate probabilities

Example:

```bash
python -m src.scripts.calibrate_codes --help
```

## Generate explainable inference

Example:

```bash
python -m src.scripts.infer_codes_explain --help
```

## Run the web application

```bash
uvicorn src.webapp.app:app --host 127.0.0.1 --port 8000
```

## Disclaimer

This repository is provided for research and engineering purposes. It is not a certified medical device and must not be used as a standalone basis for clinical decision-making without expert validation.
