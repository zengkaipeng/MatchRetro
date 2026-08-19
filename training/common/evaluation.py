from dataclasses import dataclass

import torch
from rdkit import Chem
from tqdm import tqdm

from inference.decoding import (
    greedy_inference_by_model,
)
from utils.chemistry_parse import cano_mol
from utils.data_utils import should_early_stop_by_best_epoch
from .ops import MetricCollector, MetricManager


GREEDY_EVAL_DEFAULT_MAX_LEN = 500
GREEDY_METRIC_NAMES = ("canonical_acc", "valid_smiles_rate")


@dataclass(frozen=True)
class Stage2EvaluationPolicy:
    use_greedy: bool
    primary_metric: str
    metric_names: tuple

    def selection_key(self, metrics):
        if self.use_greedy:
            return tuple(metrics[name] for name in GREEDY_METRIC_NAMES)
        return (metrics[self.primary_metric],)

    def new_metric_tracking(self):
        best_values = {name: -1.0 for name in self.metric_names}
        best_epochs = {name: -1 for name in self.metric_names}
        return best_values, best_epochs

    def update_metric_tracking(
        self, best_values, best_epochs, metrics, epoch
    ):
        for name in self.metric_names:
            value = metrics[name]
            if value > best_values[name]:
                best_values[name] = value
                best_epochs[name] = epoch

    def should_early_stop(self, best_epochs, current_epoch, history_len):
        return should_early_stop_by_best_epoch(
            best_epochs, current_epoch, history_len
        )


def create_stage2_evaluation_policy(
    use_greedy, fast_primary_metric, fast_metric_names
):
    fast_metric_names = tuple(fast_metric_names)
    if fast_primary_metric not in fast_metric_names:
        raise ValueError(
            "fast primary metric must be included in fast metric names"
        )
    if use_greedy:
        return Stage2EvaluationPolicy(
            use_greedy=True,
            primary_metric=GREEDY_METRIC_NAMES[0],
            metric_names=GREEDY_METRIC_NAMES,
        )
    return Stage2EvaluationPolicy(
        use_greedy=False,
        primary_metric=fast_primary_metric,
        metric_names=fast_metric_names,
    )


def create_model_stage2_evaluation_policy(
    model_type, use_greedy, *, distributed
):
    if model_type == "matchretro":
        return create_stage2_evaluation_policy(
            use_greedy=use_greedy,
            fast_primary_metric="overall_acc",
            fast_metric_names=(
                "token_acc", "cls_acc", "match_acc", "overall_acc"
            ),
        )
    if model_type == "ualign":
        primary_metric = "trans_acc" if distributed else "seq_acc"
        return create_stage2_evaluation_policy(
            use_greedy=use_greedy,
            fast_primary_metric=primary_metric,
            fast_metric_names=(primary_metric, "token_acc"),
        )
    raise ValueError(f"Unsupported Stage-II model: {model_type}")


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def save_model_weights(model, path):
    torch.save(unwrap_model(model).state_dict(), path)


def load_model_weights(model, path, device):
    weight = torch.load(path, map_location=device)
    unwrap_model(model).load_state_dict(weight)


def add_greedy_eval_arguments(parser):
    parser.add_argument(
        "--use_greedy_eval",
        action="store_true",
        help=(
            "use free-running greedy decoding with canonical-SMILES metrics "
            "for Stage-II validation, checkpoint selection, and final test"
        ),
    )
    parser.add_argument(
        "--max_len",
        type=int,
        default=None,
        help=(
            "maximum greedy generation length; requires --use_greedy_eval "
            f"(default when enabled: {GREEDY_EVAL_DEFAULT_MAX_LEN})"
        ),
    )
    parser.add_argument(
        "--eval_bs",
        type=int,
        default=None,
        help=(
            "greedy validation/test batch size; requires --use_greedy_eval "
            "and defaults to --bs"
        ),
    )


def resolve_greedy_eval_arguments(parser, args, model_arch):
    if not args.use_greedy_eval:
        if args.max_len is not None:
            parser.error("--max_len requires --use_greedy_eval")
        if args.eval_bs is not None:
            parser.error("--eval_bs requires --use_greedy_eval")
        return

    if args.max_len is None:
        args.max_len = GREEDY_EVAL_DEFAULT_MAX_LEN
    if args.eval_bs is None:
        args.eval_bs = args.bs

    if args.max_len <= 0:
        parser.error("--max_len must be a positive integer")
    if args.eval_bs <= 0:
        parser.error("--eval_bs must be a positive integer")

    architecture_max_len = model_arch.get("max_len")
    if architecture_max_len is not None and args.max_len > int(
        architecture_max_len
    ):
        parser.error(
            "--max_len cannot exceed the model architecture max_len "
            f"({architecture_max_len})"
        )


def _new_metric_manager():
    return MetricManager([
        MetricCollector("canonical_acc", type_fmt=":.3f"),
        MetricCollector("valid_smiles_rate", type_fmt=":.3f"),
    ])


def _strict_canonical_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return cano_mol(mol)


def _extract_starts_and_references(targets, end_token):
    starts, references = [], []
    for target in targets:
        if len(target) < 2 or target[-1] != end_token:
            raise ValueError(
                "Greedy evaluation requires targets with a start token and "
                f"a trailing {end_token}: {target}"
            )
        starts.append(target[0])
        references.append("".join(target[1:-1]))
    return starts, references


def eval_greedy_canonical(
    loader,
    model,
    model_type,
    device,
    tokenizer,
    max_len,
    pad_token="<PAD>",
    end_token="<END>",
    verbose=True,
):
    if model_type not in {"matchretro", "ualign"}:
        raise ValueError(f"Unsupported greedy evaluation model: {model_type}")
    if max_len <= 0:
        raise ValueError("max_len must be positive")

    model = model.eval()
    metrics = _new_metric_manager()
    iterator = tqdm(loader, desc="greedy eval") if verbose else loader

    for batch in iterator:
        if model_type == "ualign":
            graphs, targets = batch
            atom_symbols = None
        else:
            graphs, targets, atom_symbols, _ = batch

        start_tokens, references = _extract_starts_and_references(
            targets, end_token=end_token
        )
        predictions = greedy_inference_by_model(
            model_type=model_type,
            model=model,
            prod=graphs,
            start_tokens=start_tokens,
            atom_symbols=atom_symbols,
            device=device,
            tokenizer=tokenizer,
            max_len=max_len,
            pad_token=pad_token,
            end_token=end_token,
            use_kv_cache=True,
        )

        if len(predictions) != len(references):
            raise RuntimeError(
                "Greedy prediction count does not match reference count: "
                f"{len(predictions)} vs {len(references)}"
            )

        correct, valid = 0, 0
        for prediction, reference in zip(predictions, references):
            canonical_reference = _strict_canonical_smiles(reference)
            if canonical_reference is None:
                raise ValueError(
                    "Invalid reference SMILES encountered during greedy "
                    f"evaluation: {reference}"
                )
            canonical_prediction = _strict_canonical_smiles(prediction)
            if canonical_prediction is None:
                continue
            valid += 1
            correct += int(canonical_prediction == canonical_reference)

        batch_size = len(references)
        metrics.metrics[0].update(correct, batch_size)
        metrics.metrics[1].update(valid, batch_size)
        if verbose:
            iterator.set_postfix_str(metrics.summary_all())

    return metrics
