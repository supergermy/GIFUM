# GIFUM

Minimal, production-ready IPA pretraining repository built from the original scripts.

## What This Repo Contains

- Clean `src/` package layout.
- A single training entrypoint: `python -m gifum.train`.
- Trimmed geometry utilities: only the `Rigid` subset required by IPA.
- Core model/data code only (no duplicate model copies or notebook-only scripts).

## Project Structure

```text
src/gifum/
  config/pretrain.yaml
  data.py
  train.py
  models/
    attention.py
    geometry.py
    ipa.py
    ops.py
tests/
  test_geometry.py
  test_model_smoke.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Configure Data Paths

Edit `src/gifum/config/pretrain.yaml`:

- `data.train_data_dir`
- `data.val_data_dir`
- `data.index_parquet_path`

Expected `.pt` file fields:

- always: `S`, `X`
- complex mode additionally: `mask_chain_1`, `mask_chain_2`

Expected parquet columns:

- `id`
- `cluster_id`

## Run Training

```bash
python -m gifum.train
```

Useful overrides:

```bash
python -m gifum.train runtime.debug=true training.epochs=2
python -m gifum.train wandb.enabled=true wandb.project=my-project
```

## Key Enhancements Over Original Scripts

- Removed duplicate and unused files.
- Replaced oversized `rigid_utils.py` with a focused implementation used by IPA.
- Removed SciPy dependency from initializer code.
- Improved training loop correctness (single `zero_grad`, weighted epoch loss, optional grad clipping).
- Added robust checkpoint payloads (`latest.pt`, `best.pt`).
