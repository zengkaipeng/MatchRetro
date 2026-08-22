# Data preparation

This guide describes how to reproduce MatchRetro processed data from raw USPTO datasets. Activate the documented `modified` RDKit environment, run commands from the repository root, and keep outputs from different dataset variants separate.

## Raw data

Obtain the raw USPTO datasets by following the procedure in the [UAlign paper](https://link.springer.com/article/10.1186/s13321-024-00877-2) or downloading the raw files from [UAlign's published data](https://drive.google.com/drive/folders/1hADgJ_Sga7xVao73ChlQy74bieS-5kYX?usp=drive_link), as linked from its [`newgnn` branch](https://github.com/zengkaipeng/UAlign/tree/newgnn). These routes provide raw inputs only. MatchRetro applies its own filtering, dataset-specific reaction preparation, randomized-SMILES generation, and token-vocabulary construction, so UAlign-processed artifacts are not replacements for the outputs below.

## 1. Prepare the reaction splits

### USPTO-50K and USPTO-FULL

For USPTO-50K and USPTO-FULL, run the shared cleaner once for each raw CSV split:

```bash
python -m data_processing.clear_uspto_full_and_50k \
  --input_csv RAW_SPLIT.csv \
  --output_dir PREPARED_DATA_DIR
```

- `--input_csv`: one raw train, validation, or test CSV.
- `--output_dir`: directory for `canonicalized_<input-filename>` and the corresponding `invalid_<input-stem>/` audit directory.

The cleaner validates mapped reactions and retains accepted CSV rows unchanged.

### USPTO-MIT

For USPTO-MIT, place `train.txt`, `valid.txt`, and `test.txt` in one directory and prepare all three splits together:

```bash
python -m data_processing.clear_uspto_mit \
  --input_folder RAW_MIT_DIR \
  --output_dir PREPARED_DATA_DIR
```

- `--input_folder`: directory containing `train.txt`, `valid.txt`, and `test.txt`.
- `--output_dir`: directory for `canonicalized_raw_{train,val,test}.csv`, `invalid_{train,val,test}.json`, and `canonicalize_mit_summary.json`.
- `--single_product_only`: exclude reactions whose product SMILES contains multiple dot-separated components and produce `uspto-mit-wo-multiple-prod`; omit it to retain both single- and multiple-component products for `uspto-mit-with-multiple-prod`.

The cleaner converts the raw text splits into the common CSV schema, assigns atom-map numbers to non-product reactant atoms, and removes reactant components unrelated to the product. The audit JSON files record rejection counts and representative examples.

### Shared execution options

Both cleaners accept `--workers` and `--chunk-size`. The worker count defaults to the available CPU count minus one, with a minimum of 1. `--chunk-size` controls the number of input records grouped into each multiprocessing task and defaults to 2000; one record is a CSV row for USPTO-50K/FULL or a non-empty raw text line for USPTO-MIT. In both commands, `--output_dir` is a directory rather than an output filename. The word `raw` in historical names such as `canonicalized_raw_train.csv` does not indicate an untouched dataset; these are MatchRetro-processed outputs.

## 2. Generate randomized SMILES

Run the augmentation command for each prepared train, validation, and test CSV:

```bash
python -m data_processing.make_multi_random_smiles_dataset \
  --data_path PREPARED_SPLIT.csv \
  --output_path PROCESSED_DATA_DIR/cano_SPLIT_Nx.json \
  --n_aug N \
  --n_proc 4 \
  --seed 2026
```

- `--data_path`: one prepared reaction CSV with a `reactants>reagents>production` column.
- `--output_path`: destination JSON for this split.
- `--n_aug`: SMILES views per reaction. To reproduce the reported experiments, use 20 for USPTO-50K, 5 for USPTO-FULL, and 10 for USPTO-MIT; other experiments may use any positive value.
- `--n_proc`: worker-process count for molecule loading and SMILES generation.
- `--seed`: base seed for reproducible randomization and output ordering.

Only the augmented validation JSON is read during training. The train and test JSON files are also generated because all three splits contribute to vocabulary coverage. Randomized SMILES generation and output ordering are deterministic for a fixed seed.

## 3. Build the token vocabulary

Combine the three augmented files into one vocabulary JSON:

```bash
python -m data_processing.generate_tokens \
  --input_json PROCESSED_DATA_DIR/cano_train_Nx.json \
               PROCESSED_DATA_DIR/cano_val_Nx.json \
               PROCESSED_DATA_DIR/cano_test_Nx.json \
  --output_json PROCESSED_DATA_DIR/tokens.json \
  --max_ring_number 19
```

- `--input_json`: one or more randomized-SMILES JSON files; use all three splits for vocabulary coverage.
- `--output_json`: destination vocabulary-table JSON.
- `--max_ring_number`: pre-add every ring-closure token through this number; the default is 19, and higher ring tokens occurring in the input are retained automatically. For USPTO-50K, 10 is sufficient to reproduce the released vocabulary and is used by the example launcher.

The released USPTO-50K vocabulary JSON uses the earlier symbol-only `token_to_symbols` format. The current loader normalizes these entries to `(symbol, 0)`, preserving compatibility with the isotope-aware implementation. Newly generated vocabulary JSON files use `[symbol, isotope]` entries. Always use a serialized tokenizer and checkpoint produced from the same vocabulary.

## USPTO-50K helper script

After preparing `canonicalized_raw_{train,val,test}.csv`, use the helper script to run the randomized-SMILES and vocabulary stages for all three splits:

```bash
bash scripts/examples/uspto_50k/prepare_data.sh
```

The launcher reads `data/uspto-50k/canonicalized_raw_{train,val,test}.csv`, writes `processed_data/uspto-50k/cano_{train,val,test}_20x.json`, and creates `processed_data/uspto-50k/50k_tokens.json`. Set `DATA_ROOT`, `PROCESSED_ROOT`, `N_AUG`, `N_PROC`, `SEED`, or `MAX_RING_NUMBER` to customize these values.

## Prepared release data

Ready-to-use CSV, randomized-SMILES JSON, and vocabulary JSON files are available through [Published Data](../readme.md#published-data). Select every prepared file from the same dataset variant. For inference with a released model, also keep the serialized `token.pkl`, architecture, EMA configuration, and checkpoint matched to that variant.
