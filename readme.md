# MatchRetro

**Official implementation of _[paper title placeholder]_.**

MatchRetro predicts reactant SMILES from a product molecular graph. MatchRetro is the primary model introduced by this project. The former internal name `ExpAlign` denotes this same model, not a separate model family. The public model class is `MatchRetro`, and the corresponding inference `--model_type` value is `matchretro`.

`UAlign` is included as a reproduced baseline, not as a second model proposed by this project. MatchRetro's aligned-label construction builds on the implicit-alignment algorithmic foundation used by UAlign, so the repository retains UAlign under the same training and inference pipeline for controlled comparison. This implementation follows the algorithm in [*UAlign: pushing the limit of template-free retrosynthesis prediction with unsupervised SMILES alignment*](https://link.springer.com/article/10.1186/s13321-024-00877-2) more closely than the accompanying [official UAlign repository](https://github.com/zengkaipeng/UAlign). The "official implementation" label above refers only to the MatchRetro paper.

Both MatchRetro and the UAlign baseline provide Stage-I graph-to-SMILES training, Stage-II retrosynthesis training, beam decoding, greedy decoding, EMA support, and KV-cached inference. Historical filenames and internal helpers containing `expalign` are retained to avoid disruptive entry-point changes; they implement MatchRetro.

## Published Data

Datasets and model assets are identified by a shared variant name so that the dataset, tokenizer, model configuration, EMA configuration, and checkpoint can be matched unambiguously. The first public configuration identifier is `uspto_50k_wocls`, the USPTO-50K variant without reaction-class embeddings:

```text
configs/model_arch/uspto_50k_wocls.json
configs/ema/uspto_50k_wocls.json
```

As dataset, tokenizer, checkpoint, and additional configuration bundles are added, this section will link each matched bundle and its usage command. Do not combine files from different variant names unless the corresponding manifest says that they are compatible.

## Environment Setup

MatchRetro is tested with Linux, Python 3.10, PyTorch 2.3.0, CUDA 12.1, and PyG 2.6.1. The setup script creates either a named Conda environment or a path-based prefix, installs dependencies in stages, and verifies the result. Training and practical inference are GPU workloads; use `--allow-cpu` only for an intentional CPU-only smoke test.

### Setup

Training and aligned-label construction call `Chem.MolToSmilesGivenOrder` and therefore use the MatchRetro-modified RDKit. The following command shows the complete recommended training setup, including the installation location, RDKit installation mode, PyG acceleration packages, and RDKit build parallelism:

```bash
bash scripts/setup_environment.sh \
  --env-name matchretro-training \
  --rdkit-profile modified \
  --install-mode conda \
  --pyg-extensions always \
  --jobs 8
```

If you only want to load already-trained checkpoints for inference, use the `official` profile. It installs official RDKit 2024.09.2 directly from conda-forge and skips the modified-RDKit C++ compilation:

```bash
bash scripts/setup_environment.sh \
  --env-name matchretro-inference \
  --rdkit-profile official \
  --pyg-extensions always
```

The examples use named environments. Replace `--env-name NAME` with `--env-prefix /path/to/environment` when the environment should live on a particular disk; the names and paths are user-selected examples. The two environment selectors are mutually exclusive. Repository-local prefixes under `envs/` are supported, and that directory is ignored so environments are not accidentally committed.

The modified build starts from the official RDKit `Release_2024_09` source, applies [`rdkit_modified_code.zip`](rdkit_modified_code.zip), and installs into the selected Conda environment. Normal downstream commands then need only `conda activate`; repeated `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH` exports are not required. The compiled PyG operators are recommended for both inference and training, although their speed benefit depends on graph size, batch size, and workload.

These commands show the recommended configurations. For every setup option, including named versus prefix environments, modified-RDKit installation modes, working and source directories, PyG extensions, parallel jobs, and CPU-only verification, see [Environment setup](docs/environment_setup.md). That guide also documents the package order, verification, and troubleshooting paths.

To compile only the modified RDKit inside an existing Conda environment or another pipeline, see [Modified RDKit build](docs/modified_rdkit_build.md). That standalone path does not install PyTorch, PyG, or Numba.

### Environment verification

After activating an environment, run the verifier for the selected RDKit profile:

```bash
MATCHRETRO_RDKIT_PROFILE=official bash scripts/test_environment.sh
```

or:

```bash
MATCHRETRO_RDKIT_PROFILE=modified bash scripts/test_environment.sh
```

The verifier checks dependency versions, the selected RDKit profile, CUDA availability, MatchRetro/UAlign imports, and a model-layer forward pass. The modified build additionally runs RDKit's CTest suite and focused traversal/chemical-equivalence tests for `MolToSmilesGivenOrder`. Set `MATCHRETRO_ALLOW_CPU=1` only for an intentional CPU-only check.

#### Modified RDKit marker

A correctly installed modified training package reports:

```python
import rdkit
from rdkit import Chem

assert rdkit.__version__ == "2024.09.2"
assert rdkit.__matchretro_version__ == "2024.09.2+matchretro.1"
assert hasattr(Chem, "MolToSmilesGivenOrder")
```

The upstream `rdkit.__version__` is preserved for compatibility; `rdkit.__matchretro_version__` is the explicit MatchRetro patch marker.

## Training

Training has two stages. Stage I trains graph-to-SMILES reconstruction, and Stage II trains retrosynthesis. The aligned-label construction path is the only part that requires the modified RDKit described above.

### MatchRetro

The following historical entry-point filenames contain `expalign`, but each trains the MatchRetro model:

```text
train_ae_expalign.py
train_ae_expalign_ddp.py
train_stageII_expalign.py
train_stageII_expalign_ddp.py
```

### UAlign

```text
train_ae_ualign.py
train_ae_ualign_ddp.py
train_stageII_ualign.py
train_stageII_ualign_ddp.py
```

Use `python <entrypoint> --help` to inspect the current argument contract. Select the dataset, tokenizer, model architecture, EMA configuration, and checkpoints from one matching published-data variant; the corresponding entries will be linked in [Published Data](#published-data) as they are added.

### Stage-II evaluation

The Stage-II trainers use the existing fast, teacher-forced evaluation by default. Add `--use_greedy_eval` when validation and checkpoint selection should instead reflect free-running generation:

```bash
python train_stageII_expalign.py <other required arguments> --use_greedy_eval
```

This mode greedily decodes one reactant SMILES for each validation product and compares the canonicalized prediction with the canonicalized reference. It reports `canonical_acc` and `valid_smiles_rate`, selects checkpoints by canonical accuracy with validity as the tie-breaker, and stops early only after neither metric has improved within the configured early-stop window. The test split is decoded once after reloading the selected checkpoint.

Greedy evaluation uses KV-cached decoding and retries a batch once without the cache if CUDA runs out of memory. `--eval_bs` controls its validation/test batch size and defaults to the training `--bs`. `--max_len` controls its generation limit and defaults to 500, subject to the model architecture limit. Both arguments are accepted only together with `--use_greedy_eval`. The option is available in the single-GPU and DDP Stage-II trainers for MatchRetro and UAlign. DDP trainers also accept `--silence` to hide progress bars while retaining epoch and final summaries.

## Inference

When the task is limited to loading already-trained checkpoints for inference, no aligned training labels are constructed. In that case, the `official` profile provides the required RDKit runtime directly from conda-forge and avoids compiling the modified C++ package. Use the `modified` profile for workflows that construct aligned labels or train models.

### Batch beam-search inference

`inference.py` is the primary inference entry point for dataset evaluation with MatchRetro or the UAlign baseline. It supports batched beam search, optional SMILES augmentation, internal reranking, sharded row ranges, KV-cached decoding, and incremental JSON output. `evaluate_dir.py` evaluates one directory of output shards with canonical-SMILES Top-k accuracy.

```bash
python inference.py --help
python evaluate_dir.py --help
```

For example, the USPTO-50K MatchRetro decoding settings without test-time augmentation are:

```bash
python inference.py \
  --model_type matchretro \
  --data_path path/to/canonicalized_raw_test.csv \
  --checkpoint path/to/model.pth \
  --model_arch_path configs/model_arch/uspto_50k_wocls.json \
  --token_ckpt path/to/token.pkl \
  --output_dir results/uspto_50k_wocls/beam_aug1 \
  --device 0 \
  --bs 128 \
  --num_workers 4 \
  --max_len 500 \
  --beam_size 20 \
  --beam_token 10 \
  --beam_match 3 \
  --aug_time 1
```

The corresponding 20-view test-time augmentation example changes the output directory, batch size, augmentation count, and rank-decay coefficient:

```bash
python inference.py \
  --model_type matchretro \
  --data_path path/to/canonicalized_raw_test.csv \
  --checkpoint path/to/model.pth \
  --model_arch_path configs/model_arch/uspto_50k_wocls.json \
  --token_ckpt path/to/token.pkl \
  --output_dir results/uspto_50k_wocls/beam_aug20 \
  --device 0 \
  --bs 4 \
  --num_workers 4 \
  --max_len 500 \
  --beam_size 20 \
  --beam_token 10 \
  --beam_match 3 \
  --aug_time 20 \
  --score_alpha 0.1
```

Replace the data, checkpoint, and tokenizer paths with files from one matching published bundle. To run the reproduced baseline, use `--model_type ualign` with its matching model architecture, tokenizer, and checkpoint; MatchRetro-specific `--beam_token` and `--beam_match` settings are then ignored.

The augmentation count determines how the beam candidates are combined:

- With `--aug_time 1`, the model decodes one canonical product view. Invalid reactant SMILES are removed, chemically equivalent predictions are canonicalized and merged, and the final order follows their accumulated model probabilities from beam search.
- With `--aug_time N` for `N > 1`, the model decodes the canonical product view plus `N - 1` randomized SMILES views independently. Each branch is canonicalized and deduplicated before the ranked lists are combined. If $c_{n,r}$ is the candidate at one-based rank $r$ in view $n$, its final score is

$$
\operatorname{Score}(c)=\sum_{n=1}^{N}\sum_{r=1}^{K_n}\frac{\mathbb{I}(c=c_{n,r})}{1+\alpha(r-1)}.
$$

Contributions are therefore summed across views, so candidates supported near the top of multiple views move upward. `--score_alpha` sets $\alpha$ and defaults to `0.1`.

There is no separate reranking-mode option: `aug_time` selects the rule required for that setting. The JSON score array keeps the historical field name `prediction.logits` for compatibility. For one view it contains log accumulated probabilities; for multiple views it contains the rank-aggregation scores described above.

Use the dataset, tokenizer, model configuration, EMA configuration, and checkpoint from one matching bundle in [Published Data](#published-data).

### Single-product beam-search inference

`inference_one.py` runs beam search for one product SMILES and prints the ranked prediction object. It supports the same MatchRetro/UAlign model selection, augmentation-dependent reranking, beam controls, and KV cache as the batch entry point. Use `--output_json` to save the result; models whose architecture defines reaction classes also require `--input_class`.

```bash
python inference_one.py --help
```

### Optional greedy inference

`greedy_inference.py` provides batched one-candidate decoding for MatchRetro and UAlign. It is intended for diagnostics, lightweight checks, and workflows that explicitly need greedy decoding; beam search remains the normal released-model evaluation path. MatchRetro does not provide separate greedy prediction-result files in the released data.

```bash
python greedy_inference.py --help
```

Greedy decoding uses one unaugmented product view and writes one decoded SMILES string at `prediction.answer`. Its output has the following structure:

```json
{
  "args": {"...": "..."},
  "answer": [
    {
      "query": "reactants>>product",
      "idx": 1,
      "rxn_class": null,
      "prediction": {"answer": "predicted_reactants"},
      "answer": "reference_reactants"
    }
  ]
}
```

The root `answer` field contains the output records; within each record, `prediction.answer` is the greedy prediction and the record-level `answer` is the reference from the input file. Greedy decoding enables the KV cache by default; if a batch raises a CUDA out-of-memory error, the shared inference helper clears the failed cache state and retries that batch once without KV caching. Use `--disable_kv_cache` to disable cached decoding from the start. Generation length, batch size, row range, and output location are configurable through the options shown by `--help`.
