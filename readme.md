# MatchRetro

[![Pub](https://img.shields.io/badge/Pub-NeurIPS%202026-blue.svg)](https://openreview.net/forum?id=uh3Ctp0Yfw)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/zengkaipeng/MatchRetro?style=social)](https://github.com/zengkaipeng/MatchRetro)

**Official implementation of _Matching-while-Decoding: Enhancing Template-Free Retrosynthesis via Explicit Structural Alignment_.**

MatchRetro predicts reactant SMILES from a product molecular graph. This repository provides:

- `MatchRetro`, the model introduced by this project, which uses explicit atom-to-token alignment labels constructed from an implicit-alignment procedure;
- `UAlign`, a reproduced baseline of [*UAlign: pushing the limit of template-free retrosynthesis prediction with unsupervised SMILES alignment*](https://link.springer.com/article/10.1186/s13321-024-00877-2). This implementation follows the algorithm described in the paper more closely than the accompanying [official UAlign repository](https://github.com/zengkaipeng/UAlign).

Both implementations provide Stage-I graph-to-SMILES training, Stage-II retrosynthesis training, beam decoding, greedy decoding, EMA support, and KV-cached inference.

## Environment Setup

MatchRetro was trained on Linux with Python 3.10, PyTorch 2.3.0, CUDA 12.1, and PyG 2.6.1. The `modified` RDKit profile supports all MatchRetro functions, including data preparation, training, inference, and evaluation. The `official` profile supports only inference with released checkpoints and evaluation of released prediction results. Training and practical inference are GPU workloads.

### Setup

Create the recommended training environment with:

```bash
bash scripts/env/setup_environment.sh \
  --env-name matchretro-training \
  --rdkit-profile modified \
  --install-mode conda \
  --pyg-extensions always \
  --jobs 8
```

For inference with released checkpoints and evaluation of released prediction results only, install official RDKit 2024.09.2 directly from conda-forge without compiling the modified package:

```bash
bash scripts/env/setup_environment.sh \
  --env-name matchretro-inference \
  --rdkit-profile official \
  --pyg-extensions always
```

Replace `--env-name NAME` with `--env-prefix /path/to/environment` to install the environment at a specific location; the two options are mutually exclusive. See [Environment setup](docs/environment_setup.md) for all setup options, verification details, and troubleshooting. To compile only the modified RDKit inside an existing environment or another pipeline, see [Modified RDKit build](docs/modified_rdkit_build.md).

### Environment verification

After activating the environment, run the verifier for the selected profile:

```bash
MATCHRETRO_RDKIT_PROFILE=modified bash scripts/env/test_environment.sh
MATCHRETRO_RDKIT_PROFILE=official bash scripts/env/test_environment.sh
```

The verifier checks the selected RDKit profile, required Python packages, CUDA availability, and model imports. Setup runs this verification automatically; the command is provided for later checks.

## Published Data

The processed data, Stage-II checkpoints, and prediction results are available from [Google Drive](https://drive.google.com/drive/folders/1ciZo-QP9UuJ1EYnqulxuIAVvaH3QGOos). The public folder is organized as follows:

```text
MatchRetro (Google Drive)
|-- processed_data
|   |-- uspto-50k
|   |   |-- canonicalized_raw_{train,val,test}.csv
|   |   |-- cano_{train,val,test}_20x.json
|   |   `-- 50k_tokens.json
|   |-- uspto-full
|   |   |-- canonicalized_raw_{train,val,test}.csv
|   |   |-- cano_{train,val,test}_5x.json
|   |   `-- uspto-full-tokens-iso.json
|   |-- uspto-mit-with-multiple-prod
|   |   |-- canonicalized_raw_{train,val,test}.csv
|   |   |-- cano_10x_{train,val,test}.json
|   |   `-- uspto-mit.json
|   `-- uspto-mit-wo-multiple-prod
|       |-- canonicalized_raw_{train,val,test}.csv
|       |-- cano_10x_{train,val,test}.json
|       `-- uspto-mit.json
|-- checkpoints
|   |-- uspto-50k-class-unknown/seed-{2026,2027,2028,2029,2030}
|   |   `-- {model.pth,token.pkl}
|   |-- uspto-50k-class-known
|   |   `-- {model.pth,token.pkl}
|   |-- uspto-full
|   |   `-- {model.pth,token.pkl}
|   |-- uspto-mit-with-multiple-prod
|   |   `-- {model.pth,token.pkl}
|   `-- uspto-mit-wo-multiple-prod
|       `-- {model.pth,token.pkl}
`-- predictions
    |-- uspto-50k-class-unknown
    |   |-- aug1_sm20_bt10_ma3/seed-{2026,2027,2028,2029,2030}
    |   `-- aug20_sm20_bt10_ma3_ensemble/seed-{2026,2027,2028,2029,2030}
    |-- uspto-50k-class-known
    |   |-- aug1_sm20_bt10_ma3
    |   `-- aug20_sm20_bt10_ma3_ensemble
    |-- uspto-full
    |   |-- aug1_sm20_bt10_ma3
    |   `-- aug5_sm20_bt10_ma3_ensemble
    |-- uspto-mit-with-multiple-prod
    |   |-- aug1_sm20_bt10_ma3
    |   `-- aug5_sm20_bt10_ma3_ensemble
    `-- uspto-mit-wo-multiple-prod
        |-- aug1_sm20_bt10_ma3
        `-- aug5_sm20_bt10_ma3_ensemble
```

- **Data:** Each `processed_data/` directory contains outputs of the MatchRetro preparation pipeline: canonicalized train/validation/test CSV files, randomized-SMILES JSON files, and a token-vocabulary JSON containing the vocabulary and token-to-atom-symbol table required by the matching workflow. These ready-to-use files are provided as an alternative to reproducing the pipeline from raw USPTO data. The same randomized-SMILES and token-vocabulary JSON files are included under `release_supp/data/` when bundled with the repository release; the two local USPTO-MIT directory names abbreviate `with-multiple-prod` as `with-multi-prod` and `wo-multiple-prod` as `without-multi-prod`.
- **Checkpoints:** Each checkpoint directory contains the matching Stage-II `model.pth` and `token.pkl` files. Always use the tokenizer, architecture, EMA configuration, and checkpoint from the same dataset variant.
- **Predictions:** Prediction directories are separated by dataset, model variant, and inference setting. Directory names beginning with `aug1` contain canonical inference results produced with `aug_time=1`. Names beginning with `augN`, where `N > 1`, contain test-time augmentation (TTA) results produced from `N` product-SMILES views. This distinction corresponds directly to the canonical and TTA settings reported in the paper.
- **USPTO-50K variants:** Class-unknown uses `--num_class 0` and class-known uses `--num_class 11`. They share `configs/model_arch/uspto_50k.json` and `configs/ema/uspto_50k.json`, but their checkpoints and prediction directories remain separate.

Do not combine files from different variants unless the corresponding manifest says that they are compatible.

## Data Preparation

Obtain the raw USPTO datasets by following the procedure in the [UAlign paper](https://link.springer.com/article/10.1186/s13321-024-00877-2) or downloading the raw files from [UAlign's published data](https://drive.google.com/drive/folders/1hADgJ_Sga7xVao73ChlQy74bieS-5kYX?usp=drive_link). MatchRetro then applies its own dataset-specific workflow:

```text
raw USPTO data -> prepared reaction CSVs -> randomized-SMILES JSONs -> token-vocabulary JSON
```

The complete [Data preparation guide](docs/data_preparation.md) provides the USPTO-50K, USPTO-FULL, and USPTO-MIT cleaning commands, concise argument descriptions, augmentation settings, vocabulary construction, output conventions, and MIT single-product option.

The USPTO-50K example uses `data/uspto-50k/` as its default data root. Download `raw_train.csv`, `raw_val.csv`, and `raw_test.csv` into that directory and follow the cleaning step in the [Data preparation guide](docs/data_preparation.md) with `--output_dir data/uspto-50k` to create `canonicalized_raw_{train,val,test}.csv`. Then generate the three augmented corpora and vocabulary with:

```bash
bash scripts/examples/uspto_50k/prepare_data.sh
```

Set `DATA_ROOT` when the prepared CSVs are stored elsewhere. Users can also skip the time-consuming data-preparation workflow by downloading the processed data directly from the Google Drive link in [Published Data](#published-data). Keep the data, vocabulary, serialized tokenizer, configurations, and checkpoint within the same published dataset variant.

## Training

Training has two stages. Stage I trains graph-to-SMILES reconstruction, and Stage II trains retrosynthesis. Training requires the `modified` RDKit profile, prepared reaction data and token vocabulary, and matching model and EMA configurations. The complete data paths, training options, distributed commands, hardware guidance, and greedy-evaluation behavior are documented in the [Training guide](docs/training.md).

### MatchRetro

The USPTO-50K example runs Stage I followed by Stage II with one shared seed and defaults to class-unknown training. It expects the prepared USPTO-50K data and matching configuration files described above and is configured for four 80 GB GPUs with a per-GPU batch size of 128 in both stages. Before running it on different hardware, adjust the GPU count, per-GPU batch sizes, and gradient accumulation as described in the [Training guide](docs/training.md#configure-hardware).

```bash
bash scripts/examples/uspto_50k/train.sh
```

Use `NUM_CLASS=11 bash scripts/examples/uspto_50k/train.sh` for the class-known variant.

### UAlign

UAlign is included as a reproduced baseline with its own model and loss path. Use the local `training.ualign` entry points, but follow the official UAlign [`newgnn` branch](https://github.com/zengkaipeng/UAlign/tree/newgnn) for its dataset-specific architecture and training hyperparameters; the MatchRetro example settings should not be reused for UAlign. See the [Training guide](docs/training.md#train-the-ualign-baseline) for the available single-device and distributed commands.

## Inference and Evaluation

Activate either documented RDKit profile for inference with released checkpoints and evaluation of released prediction results.

### Inference

The complete USPTO-50K example runs canonical inference (`aug_time=1`) and 20-view test-time augmentation (`aug_time=20`) sequentially on one 80 GB GPU. It defaults to per-GPU batch sizes of 256 for canonical inference and 8 for TTA:

```bash
bash scripts/examples/uspto_50k/inference.sh
```

These batch-size defaults assume KV caching and count original reactions before each reaction is expanded into its TTA views. See [Hardware and batch sizes](docs/inference_and_evaluation.md#hardware-and-batch-sizes) for other datasets, smaller GPUs, multi-GPU sharding, and a lower-memory pre-augmentation workflow.

Use the same `NUM_CLASS` value used for training and keep the dataset, serialized tokenizer, model architecture, and checkpoint within one matching bundle. Published directories beginning with `aug1` correspond to canonical inference, while `augN` directories with `N > 1` correspond to TTA. See the [Inference and evaluation guide](docs/inference_and_evaluation.md#inference) for custom paths and devices, UAlign inference, ranking behavior, sharded execution, single-product inference, and optional greedy decoding.

### Evaluation

#### Top-k accuracy

Calculate canonical-SMILES Top-k accuracy directly from one inference output directory:

```bash
python -m evaluation.directory \
  --path <prediction-directory> \
  --top_k 1 3 5 10
```

The directory must contain only the JSON shards from one inference run. The [Inference and evaluation guide](docs/inference_and_evaluation.md#top-k-accuracy) documents the complete input contract and additional options.

#### Round-trip accuracy

Round-trip evaluation requires the [Molecular Transformer](https://github.com/pschwllr/MolecularTransformer), its stereochemistry-aware `STEREO_mixed_augm_model_average_20.pt` checkpoint, and a separate environment compatible with that repository.

1. In either MatchRetro environment, convert the retrosynthesis predictions into Molecular Transformer inputs.
2. In the Molecular Transformer environment, run forward-reaction prediction.
3. Return to the same MatchRetro environment and calculate Top-k round-trip accuracy.

Preparation and scoring use MatchRetro's RDKit version, while only forward inference runs in the legacy Molecular Transformer environment. See the [Inference and evaluation guide](docs/inference_and_evaluation.md#round-trip-accuracy) for the exact commands, forward-model parameters, and environment-switching procedure.

## License

MatchRetro is released under the [MIT License](LICENSE).
