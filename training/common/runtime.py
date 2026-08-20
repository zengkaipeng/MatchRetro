import json
import os
import pickle
import time

import pandas
import torch

from utils.data_utils import (
    fix_seed,
    get_rxn_special_tokens,
    load_model_architecture,
    load_tokenizer_from_json,
    validate_tokenizer_compatibility,
)
from utils.tokenlizer import DEFAULT_SP
from .evaluation import resolve_greedy_eval_arguments


def create_training_artifact_paths(
    args, model_type=None, run_name=None, model_filename="model.pth"
):
    run_id = run_name
    if run_id is None:
        run_id = args.log_name if args.log_name != "" else str(time.time())
    parts = [args.base_log]
    if model_type is not None:
        parts.append(model_type)
    parts.append(run_id)
    output_dir = os.path.join(*parts)
    os.makedirs(output_dir, exist_ok=True)
    return (
        os.path.join(output_dir, "log.json"),
        os.path.join(output_dir, model_filename),
        os.path.join(output_dir, "token.pkl"),
    )


def read_reaction_split(data_path, split):
    split_path = os.path.join(data_path, f"canonicalized_raw_{split}.csv")
    return pandas.read_csv(split_path)


def resolve_training_device(device_id):
    if not torch.cuda.is_available() or device_id < 0:
        return torch.device("cpu")
    return torch.device(f"cuda:{device_id}")


def set_training_seed(seed):
    fix_seed(seed)


def load_initial_training_checkpoint(model, args, device):
    if args.checkpoint == "":
        return
    weight = torch.load(args.checkpoint, map_location=device)
    strict_load = getattr(args, "strict_load", True)
    model_state = model.state_dict()
    missing = set(model_state) - set(weight)
    unexpected = set(weight) - set(model_state)

    allowed_missing = set()
    if not strict_load:
        for module_name, module in model.named_modules():
            if hasattr(module, "rxn_class_emb"):
                allowed_missing.update({
                    f"{module_name}.rxn_class_emb.weight",
                    f"{module_name}.lin.weight",
                    f"{module_name}.lin.bias",
                })

    if unexpected:
        raise RuntimeError(
            "Checkpoint contains unexpected model keys: "
            + ", ".join(sorted(unexpected))
        )
    if missing and missing != allowed_missing:
        raise RuntimeError(
            "Checkpoint must either be complete or omit exactly the "
            "Stage-I class-conditioning parameter set. Missing keys: "
            + ", ".join(sorted(missing))
        )
    mismatched_shapes = [
        key for key in set(model_state) & set(weight)
        if model_state[key].shape != weight[key].shape
    ]
    if mismatched_shapes:
        raise RuntimeError(
            "Checkpoint has incompatible tensor shapes for: "
            + ", ".join(sorted(mismatched_shapes))
        )
    if missing:
        print(
            "[INFO] Initializing class-conditioning parameters that are "
            "absent from the Stage-I checkpoint: "
            + ", ".join(sorted(missing))
        )

    return model.load_state_dict(weight, strict=strict_load)


def load_training_tokenizer(args, sp_token, *, require_token_to_atom):
    if args.checkpoint != "":
        assert args.token_ckpt != "", "require token_ckpt when checkpoint is given"
        with open(args.token_ckpt, "rb") as fin:
            tokenizer = pickle.load(fin)
        validate_tokenizer_compatibility(
            tokenizer, sp_token, context=args.token_ckpt
        )
        return tokenizer

    assert args.token_path != "", "file containing all tokens are required"
    return load_tokenizer_from_json(
        args.token_path,
        sp_token=sp_token,
        require_token_to_atom=require_token_to_atom,
    )


def prepare_stage1_runtime(args, *, require_token_to_atom):
    model_arch = load_model_architecture(args.model_arch_path)
    num_class = args.num_class or None
    sp_token = DEFAULT_SP | get_rxn_special_tokens(num_class)
    tokenizer = load_training_tokenizer(
        args, sp_token, require_token_to_atom=require_token_to_atom
    )
    model_arch["n_words"] = tokenizer.get_token_size()
    model_arch["n_class"] = None
    return tokenizer, model_arch


def prepare_stage2_runtime(args, parser, *, require_token_to_atom):
    model_arch = load_model_architecture(args.model_arch_path)
    resolve_greedy_eval_arguments(parser, args, model_arch)
    num_class = args.num_class or None
    sp_token = DEFAULT_SP | get_rxn_special_tokens(num_class)
    tokenizer = load_training_tokenizer(
        args, sp_token, require_token_to_atom=require_token_to_atom
    )
    model_arch["n_words"] = tokenizer.get_token_size()
    model_arch["n_class"] = num_class
    return tokenizer, model_arch


def load_ema_configuration(args):
    if not args.use_ema:
        return None
    if args.ema_config == "":
        raise ValueError("--use_ema requires --ema_config")
    with open(args.ema_config) as fin:
        return json.load(fin)
