# Inference and evaluation guide

This guide describes released-model inference and evaluation. For complete dataset-specific inference parameters, refer to the implementation details in the paper appendix. The `official` RDKit profile supports inference with released checkpoints and evaluation of released prediction results; the `modified` profile also supports these workflows. Environment creation is documented in [Environment setup](environment_setup.md), and commands below should be run from the repository root unless stated otherwise.

## Inference

### Dataset beam-search inference

`inference.beam_dataset` is the primary inference module for dataset evaluation with MatchRetro or the UAlign baseline. It supports batched beam search, optional SMILES augmentation, internal reranking, sharded row ranges, KV-cached decoding, and incremental JSON output. Its complete options are available with:

```bash
python -m inference.beam_dataset --help
```

After training, run canonical inference (`aug_time=1`) and 20-view test-time augmentation (TTA, `aug_time=20`) with:

```bash
bash scripts/examples/uspto_50k/inference.sh
```

The default paths use the Stage-II checkpoint and tokenizer produced by `scripts/examples/uspto_50k/train.sh` for seed 2026. Set `NUM_CLASS` to the value used for training. When using another trained or published bundle, set `CHECKPOINT`, `TOKEN_CKPT`, `MODEL_ARCH_PATH`, and `DATA_ROOT` to matching assets; use `DEVICE`, `CANONICAL_BS`, `TTA_BS`, and `OUTPUT_ROOT` to adapt the run to another machine.

The example uses beam size 20, MatchRetro token beam 10, match beam 3, maximum length 500, and KV caching. To run the reproduced UAlign baseline, use `--model_type ualign` with its matching model architecture, tokenizer, and checkpoint; MatchRetro-specific `--beam_token` and `--beam_match` settings are then ignored.

To process disjoint row ranges on multiple devices, run the same module with different `--start_id`, `--end_id`, and `--device` values and then evaluate the output directory with `python -m evaluation.directory --help`.

### Hardware and batch sizes

The USPTO-50K example runs canonical and TTA inference sequentially on one GPU. The following MatchRetro per-GPU batch sizes are recommended starting points for 80 GB GPUs:

| Dataset | Canonical setting | Canonical batch size | TTA setting | TTA batch size |
|---|---|---:|---|---:|
| USPTO-50K | `aug1` | 256 | `aug20` | 8 |
| USPTO-MIT | `aug1` | 96 | `aug5` | 24 |
| USPTO-FULL | `aug1` | 8 | `aug5` | 2 |

These values assume KV caching is enabled. For on-the-fly TTA, `--bs` counts original, non-augmented reaction rows; each row is expanded into `aug_time` product-SMILES views before decoding. For example, the USPTO-50K TTA batch size of 8 produces 160 views per batch when `aug_time=20`.

Set `CANONICAL_BS` and `TTA_BS` to change the USPTO-50K example defaults. For direct module calls, use `--bs`. Reduce the per-GPU batch size when memory is insufficient; multiple GPUs increase throughput by assigning disjoint row ranges rather than changing these per-GPU values.

If on-the-fly TTA still exceeds GPU memory with `--bs 1`, one original reaction is still expanded into `aug_time` views in the same batch. The inference runtime automatically retries a KV-cache out-of-memory error once without caching, but this reduces inference speed. To retain KV-cached decoding on a smaller GPU, users can implement the following alternative:

1. Pre-generate the `N` product-SMILES views for each reaction and preserve their original-reaction identifier.
2. Run the expanded rows with `--aug_time 1`, batching or sharding individual views independently.
3. Group the prediction objects by original reaction and apply the TTA merge rule with `inference.rerank.rerank_predictions`.

The repository does not provide this pre-augmentation and file-level post-merging pipeline. The result is equivalent to on-the-fly TTA only when the product views, beam settings, canonicalization, `score_alpha`, and grouping are identical.

### Canonical and TTA ranking

The augmentation count selects the inference setting and determines how beam candidates are combined; there is no separate ranking-mode argument.

**Canonical inference (`--aug_time 1`).** The model decodes one canonical product view. Invalid reactant SMILES are removed. If $s_j$ is a valid raw beam candidate with log probability $\ell_j$, all candidates with the same canonical reactant SMILES $c$ are merged in probability space:

$$
\operatorname{Score}_{\mathrm{canonical}}(c)
=\log\sum_{j:\operatorname{Can}(s_j)=c}\exp(\ell_j).
$$

Candidates are sorted by this accumulated log probability rather than by the score of one representative beam.

**TTA inference (`--aug_time N`, `N > 1`).** The model decodes the canonical product view plus `N - 1` randomized SMILES views independently. Within each view, invalid candidates are removed and equivalent candidates are merged using the canonical equation above. The resulting per-view lists are then combined by rank. If $c_{n,r}$ is the candidate at one-based rank $r$ after canonical merging in view $n$, its final score is

$$
\operatorname{Score}(c)=\sum_{n=1}^{N}\sum_{r=1}^{K_n}\frac{\mathbb{I}(c=c_{n,r})}{1+\alpha(r-1)}.
$$

Contributions are summed across views, so candidates supported near the top of multiple views move upward. `--score_alpha` sets $\alpha$ and defaults to `0.1`. Published directories beginning with `aug1` correspond to the paper's canonical setting, while `augN` directories for `N > 1` correspond to its TTA setting.

The JSON score array keeps the historical field name `prediction.logits` for compatibility. For canonical inference it contains log accumulated probabilities; for TTA inference it contains the rank-aggregation scores described above.

### Single-product and greedy inference

`inference.beam_single` runs beam search for one product SMILES and prints the ranked prediction object. It supports the same MatchRetro/UAlign model selection, augmentation-dependent reranking, beam controls, and KV cache as the dataset entry point. Use `--output_json` to save the result; models whose architecture defines reaction classes also require `--input_class`.

```bash
python -m inference.beam_single --help
```

`inference.greedy_dataset` provides batched one-candidate decoding for MatchRetro and UAlign. It is intended for diagnostics, lightweight checks, and workflows that explicitly need greedy decoding; beam search remains the normal released-model evaluation path. MatchRetro does not provide separate greedy prediction-result files in the released data.

```bash
python -m inference.greedy_dataset --help
```

Greedy inference uses one unaugmented product view and writes one SMILES string at `prediction`:

```json
{
  "args": {"...": "..."},
  "answer": [
    {
      "query": "reactants>>product",
      "idx": 1,
      "rxn_class": null,
      "prediction": "predicted_reactants",
      "answer": "reference_reactants"
    }
  ]
}
```

The root `answer` field contains the output records; within each record, `prediction` is the greedy prediction and `answer` is the reference from the input file. Greedy results intentionally use a different format from beam-search results and cannot be passed directly to the Top-k or round-trip evaluation pipeline.

Greedy decoding enables the KV cache by default; if a batch raises a CUDA out-of-memory error, the shared inference helper clears the failed cache state and retries that batch once without KV caching. Use `--disable_kv_cache` to disable cached decoding from the start. Generation length, batch size, row range, and output location are configurable through the options shown by `--help`.

For TTA with one candidate per product view, use `inference.beam_dataset` with the desired `--aug_time` and set all beam sizes to 1:

```bash
python -m inference.beam_dataset \
  <bundle-and-data-options> \
  --aug_time N \
  --beam_size 1 \
  --beam_token 1 \
  --beam_match 1 \
  --output_dir <prediction-directory>
```

This route retains built-in TTA merging and the beam-compatible output format used by the evaluation pipeline.

## Evaluation

### Top-k accuracy

Run canonical-SMILES Top-k evaluation with:

```bash
python -m evaluation.directory \
  --path <prediction-directory> \
  --top_k 1 3 5 10
```

`evaluation.directory` reads every directly contained `.json` file as an inference shard and does not select files by prefix. The directory must therefore contain only shards from one seed and one inference profile, each with the expected `args` and `answer` fields. Keep `index.json`, metric summaries, single-product outputs, and JSON files from other runs outside this directory. Non-JSON files and subdirectories are ignored. Use `--beam N` to search at most the first `N` predictions; it is automatically raised to at least the largest requested Top-k value.

### Round-trip accuracy

Round-trip evaluation uses MatchRetro's retrosynthesis candidates as inputs to a fixed forward-reaction model and checks whether the predicted product recovers the original product. The reported evaluation protocol uses the MatchRetro environment for RDKit-sensitive input preparation and metric calculation and uses the Molecular Transformer environment only for forward inference. This separation is part of the evaluation protocol: the legacy Molecular Transformer environment contains RDKit 2018.03.4, whose SMILES parsing and canonicalization behavior differs from RDKit 2024.09.2 and can mark or normalize MatchRetro predictions differently.

#### Prepare forward-model inputs

First activate either MatchRetro profile from [Environment setup](environment_setup.md) and verify that it is running with RDKit 2024.09.2 rather than the Molecular Transformer environment. Prepare the forward-model inputs from a clean inference directory:

```bash
python -m data_processing.prepare_round_input \
  --data_path <prediction-directory> \
  --output_folder <round-trip-directory>
```

This creates `<round-trip-directory>/index.json` and `<round-trip-directory>/src.txt`. The preparation command inspects all directly contained `.json` files with a list-valued `answer`, so the prediction directory should follow the same one-run-only rule as Top-k evaluation.

#### Run forward prediction

Next, use a separate environment that follows the [Molecular Transformer](https://github.com/pschwllr/MolecularTransformer) installation requirements. The reference forward environment uses Python 3.5.6 and RDKit 2018.03.4. If an in-tree modified RDKit was activated through `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH`, start a clean shell or remove those overrides before activating Molecular Transformer. Run `translate.py` from the Molecular Transformer checkout with the stereochemistry-aware averaged checkpoint `STEREO_mixed_augm_model_average_20.pt`:

```bash
cd /path/to/MolecularTransformer

python translate.py \
  -model /path/to/STEREO_mixed_augm_model_average_20.pt \
  -src <round-trip-directory>/src.txt \
  -output <round-trip-directory>/mol-trans-pred.txt \
  -fast \
  -gpu 0 \
  -batch_size 1024 \
  -max_length 500 \
  -verbose
```

This is the forward command used for the reported evaluation. Do not add `-beam_size 1`. The reference checkout defaults to `beam_size=5` and `n_best=1`, so it searches five beams and writes one product prediction per line of `src.txt`; changing to greedy forward decoding changes the results. The checkpoint choice, default beam behavior, `-fast`, and maximum length belong to the result-defining protocol; `-gpu` selects the device and `-batch_size` may be reduced if memory is insufficient.

#### Calculate round-trip accuracy

Finally, leave the Molecular Transformer environment, reactivate the same MatchRetro environment used for preparation, and calculate round-trip accuracy from the MatchRetro repository root:

```bash
python -m evaluation.round_trip \
  --query_file <round-trip-directory>/index.json \
  --prediction_file <round-trip-directory>/mol-trans-pred.txt \
  --beams 20
```

Do not calculate the reported metric in the Molecular Transformer environment. With `--beams 20`, the evaluator reports Top-1, Top-3, Top-5, Top-10, and Top-20 round-trip accuracy.
