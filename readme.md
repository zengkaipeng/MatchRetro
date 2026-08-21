# MatchRetro

**Official implementation of _[paper title placeholder]_.**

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

Training has two stages. Stage I trains graph-to-SMILES reconstruction, and Stage II trains retrosynthesis. Use the `modified` RDKit profile for training; its `Chem.MolToSmilesGivenOrder` API is specifically required to construct aligned labels.

End-to-end workflow examples are located under `scripts/examples/`. Run training commands from the repository root; MatchRetro does not require package installation because Python loads the training modules directly from the checkout. The complete training options, data/configuration variables, distributed commands, hardware guidance, and greedy-evaluation behavior are documented in the [Training guide](docs/training.md).

### MatchRetro

The complete single-node USPTO-50K example runs MatchRetro Stage I and Stage II with one shared seed. Its unchanged defaults are designed for four 80 GB GPUs, using four training processes and a per-rank batch size of 128 in both stages. Running these defaults with fewer GPUs can cause device errors, while GPUs with less memory can run out of memory. The example defaults to the class-unknown variant:

```bash
bash scripts/examples/uspto_50k/train.sh
```

Use `NUM_CLASS=11 bash scripts/examples/uspto_50k/train.sh` for the class-known variant. For another machine, set `NPROC_PER_NODE` to the available GPU count, reduce `STAGE1_BS` and `STAGE2_BS` as needed, and increase `STAGE1_GRAD_ACCUM_STEPS` and `STAGE2_GRAD_ACCUM_STEPS` when preserving the effective batch size. See the [Training guide](docs/training.md#hardware-configuration) for the hardware guidance and remaining customization variables.

### UAlign

UAlign is included as a reproduced baseline with its own model and loss path. Use the local `training.ualign` entry points, but follow the official UAlign [`newgnn` branch](https://github.com/zengkaipeng/UAlign/tree/newgnn) for its dataset-specific architecture and training hyperparameters; the MatchRetro example settings should not be reused for UAlign. See the [Training guide](docs/training.md#ualign-baseline) for the available single-device and distributed commands.

## Inference and Evaluation

Both RDKit profiles support inference with released checkpoints and evaluation of released prediction results. If that is the only required workflow, the `official` profile provides the required RDKit runtime directly from conda-forge and avoids C++ compilation; use the `modified` profile for the complete workflow.

### Batch beam-search inference

`inference.beam_dataset` is the primary inference module for dataset evaluation with MatchRetro or the UAlign baseline. It supports batched beam search, optional SMILES augmentation, internal reranking, sharded row ranges, KV-cached decoding, and incremental JSON output.

```bash
python -m inference.beam_dataset --help
```

The complete USPTO-50K example runs canonical inference (`aug_time=1`) and 20-view test-time augmentation (`aug_time=20`) for one checkpoint:

```bash
bash scripts/examples/uspto_50k/inference.sh
```

Use the same `NUM_CLASS` value used for training. Set `CHECKPOINT`, `TOKEN_CKPT`, `DATA_ROOT`, `DEVICE`, and the other variables documented in the [Inference and evaluation guide](docs/inference_and_evaluation.md) when using a different bundle or machine.

Replace the data, checkpoint, and tokenizer paths with files from one matching published bundle. To run the reproduced baseline, use `--model_type ualign` with its matching model architecture, tokenizer, and checkpoint; MatchRetro-specific `--beam_token` and `--beam_match` settings are then ignored.

The augmentation count selects the canonical or TTA inference setting and determines how beam candidates are combined:

- **Canonical inference (`--aug_time 1`):** The model decodes one canonical product view. Invalid reactant SMILES are removed, chemically equivalent predictions are canonicalized and merged, and the final order follows their accumulated model probabilities from beam search.
- **TTA inference (`--aug_time N`, `N > 1`):** The model decodes the canonical product view plus `N - 1` randomized SMILES views independently. Each branch is canonicalized and deduplicated before the ranked lists are combined. If $c_{n,r}$ is the candidate at one-based rank $r$ in view $n$, its final score is

$$
\operatorname{Score}(c)=\sum_{n=1}^{N}\sum_{r=1}^{K_n}\frac{\mathbb{I}(c=c_{n,r})}{1+\alpha(r-1)}.
$$

Contributions are therefore summed across views, so candidates supported near the top of multiple views move upward. `--score_alpha` sets $\alpha$ and defaults to `0.1`.

There is no separate reranking-mode option: `aug_time` selects the rule required for that setting. The JSON score array keeps the historical field name `prediction.logits` for compatibility. For canonical inference it contains log accumulated probabilities; for TTA inference it contains the rank-aggregation scores described above.

Use the dataset, tokenizer, model configuration, EMA configuration, and checkpoint from one matching bundle in [Published Data](#published-data).

### Top-k accuracy

Calculate canonical-SMILES Top-k accuracy directly from one inference output directory:

```bash
python -m evaluation.directory \
  --path <prediction-directory> \
  --top_k 1 3 5 10
```

The directory must contain only the JSON shards from one inference run. Do not mix seeds, inference profiles, or auxiliary JSON files in it. The [Inference and evaluation guide](docs/inference_and_evaluation.md#top-k-accuracy) documents the input contract and additional options.

### Round-trip accuracy

Round-trip evaluation has three stages: prepare `index.json` and Molecular Transformer `src.txt` in the MatchRetro environment, run the [Molecular Transformer](https://github.com/pschwllr/MolecularTransformer) forward model in its legacy environment, and return to the MatchRetro environment for scoring. The environment boundary is important because preprocessing and scoring depend on RDKit 2024.09.2 parsing and canonicalization, whereas the Molecular Transformer environment contains an older RDKit whose behavior can change which predictions are considered valid or equivalent.

Use the stereochemistry-aware averaged checkpoint `STEREO_mixed_augm_model_average_20.pt`. The exact preparation, environment switching, forward-model parameters, beam behavior, and scoring commands are provided in the [Inference and evaluation guide](docs/inference_and_evaluation.md#round-trip-accuracy).

### Single-product beam-search inference

`inference.beam_single` runs beam search for one product SMILES and prints the ranked prediction object. It supports the same MatchRetro/UAlign model selection, augmentation-dependent reranking, beam controls, and KV cache as the dataset entry point. Use `--output_json` to save the result; models whose architecture defines reaction classes also require `--input_class`.

```bash
python -m inference.beam_single --help
```

### Optional greedy inference

`inference.greedy_dataset` provides batched one-candidate decoding for MatchRetro and UAlign. It is intended for diagnostics, lightweight checks, and workflows that explicitly need greedy decoding; beam search remains the normal released-model evaluation path. MatchRetro does not provide separate greedy prediction-result files in the released data.

```bash
python -m inference.greedy_dataset --help
```

Greedy decoding uses one unaugmented product view and writes one decoded SMILES string at `prediction.answer`. Its output structure and detailed options are documented in the [Inference and evaluation guide](docs/inference_and_evaluation.md#single-product-and-greedy-inference).

The root `answer` field contains the output records; within each record, `prediction.answer` is the greedy prediction and the record-level `answer` is the reference from the input file. Greedy decoding enables the KV cache by default; if a batch raises a CUDA out-of-memory error, the shared inference helper clears the failed cache state and retries that batch once without KV caching. Use `--disable_kv_cache` to disable cached decoding from the start. Generation length, batch size, row range, and output location are configurable through the options shown by `--help`.

## License

MatchRetro is released under the [MIT License](LICENSE).
