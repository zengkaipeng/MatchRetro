# Data preparation

This guide describes how to reproduce MatchRetro processed data from raw USPTO datasets. Activate the documented `modified` RDKit environment, run commands from the repository root, and keep outputs from different dataset variants separate.

## Raw data

Obtain the raw USPTO datasets by following the procedure in the [UAlign paper](https://link.springer.com/article/10.1186/s13321-024-00877-2) or downloading the raw files from [UAlign's published data](https://drive.google.com/drive/folders/1hADgJ_Sga7xVao73ChlQy74bieS-5kYX?usp=drive_link), as linked from its [`newgnn` branch](https://github.com/zengkaipeng/UAlign/tree/newgnn). These routes provide raw inputs only. MatchRetro applies its own filtering, dataset-specific reaction preparation, randomized-SMILES generation, and token-vocabulary construction, so UAlign-processed artifacts are not replacements for the outputs below.

## 1. Prepare the reaction splits

For USPTO-50K and USPTO-FULL, run the shared cleaner once for each raw CSV split:

```bash
python -m data_processing.clear_uspto_full_and_50k \
  --input_csv RAW_SPLIT.csv \
  --output_dir PREPARED_DATA_DIR
```

- `--input_csv`: one raw train, validation, or test CSV.
- `--output_dir`: directory for `canonicalized_<input-filename>` and the invalid-reaction audit files.
- `--workers`: worker-process count; the default is the available CPU count minus one, with a minimum of 1.
- `--chunk-size`: number of CSV rows submitted in each worker task; the default is 2000.

The cleaner validates mapped reactions and retains accepted CSV rows unchanged.

For USPTO-MIT, place `train.txt`, `valid.txt`, and `test.txt` in one directory and prepare all three splits together:

```bash
python -m data_processing.clear_uspto_mit \
  --input_folder RAW_MIT_DIR \
  --output_dir PREPARED_DATA_DIR
```

- `--input_folder`: directory containing `train.txt`, `valid.txt`, and `test.txt`.
- `--output_dir`: directory for `canonicalized_raw_{train,val,test}.csv` and the audit JSON files.
- `--single_product_only`: optional filter that produces `uspto-mit-wo-multiple-prod`; without it, the cleaner retains both single- and multiple-component products for `uspto-mit-with-multiple-prod`.
- `--workers`: worker-process count; the default is the available CPU count minus one, with a minimum of 1.
- `--chunk-size`: number of raw lines submitted in each worker task; the default is 2000.

The USPTO-MIT cleaner converts the raw text splits into the common CSV schema, assigns new atom-map numbers to non-product reactant atoms, and removes reactant components with no mapped atoms in the product. The single-product option follows UAlign's filtering rule and excludes reactions whose product SMILES contains multiple dot-separated molecular components.

Each MIT split produces an audit JSON containing rejection counts and representative examples. With `--single_product_only`, multiple-product rejections are recorded under `multiple_product_molecules`; the combined summary records the setting and per-split counts.

Both cleaners treat `--output_dir` as a directory. The word `raw` in historical output names such as `canonicalized_raw_train.csv` does not indicate an untouched dataset; these files are MatchRetro-processed outputs.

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
- `--n_aug`: SMILES views per reaction; use 20 for USPTO-50K, 5 for USPTO-FULL, and 10 for USPTO-MIT.
- `--n_proc`: worker-process count for molecule loading and SMILES generation.
- `--seed`: base seed for reproducible randomization and output ordering.

Only the augmented validation JSON is read during training. The train and test JSON files are also generated because all three splits contribute to vocabulary coverage. Randomized SMILES and output ordering are deterministic for a fixed seed and software environment; canonical SMILES remain defined by the RDKit version used to prepare the CSV files.

## 3. Build the token vocabulary

Combine the three augmented files into one vocabulary JSON:

```bash
python -m data_processing.generate_tokens \
  --input_json PROCESSED_DATA_DIR/cano_train_Nx.json \
               PROCESSED_DATA_DIR/cano_val_Nx.json \
               PROCESSED_DATA_DIR/cano_test_Nx.json \
  --output_json PROCESSED_DATA_DIR/tokens.json \
  --max_ring_number 10
```

- `--input_json`: one or more randomized-SMILES JSON files; use all three splits for vocabulary coverage.
- `--output_json`: destination vocabulary-table JSON.
- `--max_ring_number`: pre-add every ring-closure token through this number. Use 10 for USPTO-50K; this covers its released vocabulary, while higher ring tokens occurring in the input are retained automatically.

The historical USPTO-50K vocabulary JSON stores symbol-only `token_to_symbols` values. The current loader normalizes them to `(symbol, 0)` so the released non-isotope data remains compatible with isotope-aware MatchRetro code. Newly generated vocabulary JSON files store `[symbol, isotope]` entries. Always use a serialized tokenizer and checkpoint produced from the same vocabulary.

## 4. USPTO-50K example

After preparing `canonicalized_raw_{train,val,test}.csv`, run the augmentation and vocabulary stages for all three splits with:

```bash
bash scripts/examples/uspto_50k/prepare_data.sh
```

The launcher reads `data/uspto-50k/canonicalized_raw_{train,val,test}.csv`, writes `processed_data/uspto-50k/cano_{train,val,test}_20x.json`, and creates `processed_data/uspto-50k/50k_tokens.json`. Set `DATA_ROOT`, `PROCESSED_ROOT`, `N_AUG`, `N_PROC`, `SEED`, or `MAX_RING_NUMBER` to customize these values.

## Prepared release data

Ready-to-use CSV, randomized-SMILES JSON, and vocabulary JSON files are available through [Published Data](../readme.md#published-data). Select every prepared file from the same dataset variant. For inference with a released model, also keep the serialized `token.pkl`, architecture, EMA configuration, and checkpoint matched to that variant.

Run any module with `--help` for its complete command-line interface.
