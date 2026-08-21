# Inference and evaluation guide

This guide describes released-model inference and evaluation. The `official` RDKit profile supports inference with released checkpoints and evaluation of released prediction results; the `modified` profile also supports these workflows. Environment creation belongs in [Environment setup](environment_setup.md), and commands below should be run from the repository root unless stated otherwise.

## Inference

### USPTO-50K example

After training, run canonical inference (`aug_time=1`) and 20-view test-time augmentation (TTA, `aug_time=20`) with:

```bash
bash scripts/examples/uspto_50k/inference.sh
```

The default paths use the Stage-II checkpoint and tokenizer produced by `scripts/examples/uspto_50k/train.sh` for seed 2026. Set `NUM_CLASS` to the value used for training. When using another trained or published bundle, set `CHECKPOINT`, `TOKEN_CKPT`, `MODEL_ARCH_PATH`, and `DATA_ROOT` to matching assets; use `DEVICE`, `CANONICAL_BS`, `TTA_BS`, and `OUTPUT_ROOT` to adapt the run to another machine.

`inference.beam_dataset` is the normal released-model evaluation entry point. The example uses beam size 20, MatchRetro token beam 10, match beam 3, maximum length 500, and KV caching. It runs canonical inference with `aug_time=1` and log-probability ranking, then 20-view TTA inference with `aug_time=20` and rank aggregation; there is no separate ranking-mode argument. Published directories beginning with `aug1` correspond to the paper's canonical setting, while `augN` directories for `N > 1` correspond to its TTA setting.

To process disjoint row ranges on multiple devices, run the same module with different `--start_id`, `--end_id`, and `--device` values and then evaluate the output directory with `python -m evaluation.directory --help`.

### Single-product and greedy inference

Use `python -m inference.beam_single --help` to run beam search for one product. Use `python -m inference.greedy_dataset --help` for diagnostic one-candidate dataset decoding. Greedy inference uses one unaugmented product view and writes one SMILES string at `prediction.answer`:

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

For exact reproduction, first activate the `modified` MatchRetro environment from [Environment setup](environment_setup.md), which is the profile used to prepare and score the reported round-trip artifacts, and verify that it is running with RDKit 2024.09.2 rather than the Molecular Transformer environment. The `official` profile remains sufficient for ordinary inference and evaluation with released assets. Prepare the forward-model inputs from a clean inference directory:

```bash
python -m data_processing.prepare_round_input \
  --data_path <prediction-directory> \
  --output_folder <round-trip-directory>
```

This creates `<round-trip-directory>/index.json` and `<round-trip-directory>/src.txt`. The preparation command inspects all directly contained `.json` files with a list-valued `answer`, so the prediction directory should follow the same one-run-only rule as Top-k evaluation.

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

Finally, leave the Molecular Transformer environment, reactivate the same MatchRetro environment used for preparation, and calculate round-trip accuracy from the MatchRetro repository root:

```bash
python -m evaluation.round_trip \
  --query_file <round-trip-directory>/index.json \
  --prediction_file <round-trip-directory>/mol-trans-pred.txt \
  --beams 20
```

Do not calculate the reported metric in the Molecular Transformer environment. With `--beams 20`, the evaluator reports Top-1, Top-3, Top-5, Top-10, and Top-20 round-trip accuracy.

## Relationship to the paper

The paper reports the complete dataset-specific inference settings and results for USPTO-50K, USPTO-MIT, and USPTO-FULL. Use the checkpoint, tokenizer, architecture, inference profile, and evaluation protocol from one matching reported or published variant.
