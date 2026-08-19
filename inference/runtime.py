import json
import os
import pickle
from dataclasses import dataclass

import torch

from model.matchretro import MatchRetro
from model.ualign import UAlign

from utils.Dataset import col_fn_Inference, col_fn_Inference_matchretro
from utils.data_utils import (
    fix_seed,
    get_rxn_special_tokens,
    load_model_architecture,
    parse_num_class,
    validate_model_architecture,
    validate_tokenizer_compatibility,
)
from utils.tokenlizer import DEFAULT_SP
from .decoding import beam_search_by_model, greedy_inference_by_model


@dataclass(frozen=True)
class InferenceRuntime:
    model_type: str
    model: torch.nn.Module
    tokenizer: object
    model_arch: dict
    device: torch.device
    use_rxn_class: bool
    collate_fn: object


def add_model_bundle_arguments(parser):
    parser.add_argument(
        "--model_type",
        default="matchretro",
        choices=["matchretro", "ualign"],
        help="MatchRetro (primary model) or UAlign (reproduced baseline)",
    )
    parser.add_argument("--seed", type=int, default=2023, help="random seed")
    parser.add_argument(
        "--device", default=-1, type=int, help="cuda device id"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="checkpoint path"
    )
    parser.add_argument(
        "--model_arch_path",
        required=True,
        type=str,
        help="json path of model architecture",
    )
    parser.add_argument(
        "--token_ckpt",
        type=str,
        required=True,
        help="tokenizer checkpoint path",
    )
    parser.add_argument(
        "--num_class",
        type=parse_num_class,
        default=0,
        help="number of reaction classes; use 0 for class-unknown mode",
    )


def add_generation_arguments(parser, num_workers_default):
    parser.add_argument(
        "--max_len",
        default=500,
        type=int,
        help="max number of generated tokens",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=num_workers_default,
        help="number of dataloader workers",
    )
    parser.add_argument(
        "--disable_kv_cache",
        action="store_true",
        help="disable KV cache in decoding and recompute decoder states each step",
    )


def add_beam_arguments(parser):
    parser.add_argument(
        "--aug_time",
        default=1,
        type=int,
        help="SMILES views per product; 1 disables test-time augmentation",
    )
    parser.add_argument(
        "--beam_size",
        type=int,
        default=20,
        help="base beam size for sequence decoding",
    )
    parser.add_argument(
        "--beam_token",
        type=int,
        default=None,
        help="MatchRetro token beam size; None means using beam_size",
    )
    parser.add_argument(
        "--beam_match",
        type=int,
        default=5,
        help="MatchRetro match-position beam size",
    )
    parser.add_argument(
        "--score_alpha",
        type=float,
        default=0.1,
        help="rank-decay alpha for reranking when aug_time > 1",
    )


def resolve_inference_arguments(parser, args):
    if args.max_len <= 0:
        parser.error("--max_len must be positive")
    if args.num_workers < 0:
        parser.error("--num_workers cannot be negative")
    if hasattr(args, "bs") and args.bs <= 0:
        parser.error("--bs must be positive")
    if hasattr(args, "aug_time"):
        if args.aug_time <= 0:
            parser.error("--aug_time must be positive")
        if args.beam_size <= 0:
            parser.error("--beam_size must be positive")
        if args.beam_token is not None and args.beam_token <= 0:
            parser.error("--beam_token must be positive when provided")
        if args.beam_match <= 0:
            parser.error("--beam_match must be positive")
        if args.aug_time > 1 and args.score_alpha <= 0:
            parser.error("--score_alpha must be positive when aug_time > 1")


def load_inference_runtime(args):
    if not torch.cuda.is_available() or args.device < 0:
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.device}")

    fix_seed(args.seed)
    with open(args.token_ckpt, "rb") as fin:
        tokenizer = pickle.load(fin)
    model_arch = dict(
        validate_model_architecture(
            load_model_architecture(args.model_arch_path)
        )
    )
    num_class = args.num_class or None
    model_arch["n_class"] = num_class

    architecture_max_len = model_arch.get("max_len")
    if architecture_max_len is not None and args.max_len > int(
        architecture_max_len
    ):
        raise ValueError(
            "--max_len cannot exceed the model architecture max_len "
            f"({architecture_max_len})"
        )

    use_rxn_class = num_class is not None
    special_tokens = DEFAULT_SP | get_rxn_special_tokens(num_class)
    validate_tokenizer_compatibility(
        tokenizer, special_tokens, context=args.token_ckpt
    )
    model_arch["n_words"] = tokenizer.get_token_size()

    if args.model_type == "ualign":
        model = UAlign(**model_arch).to(device).eval()
        collate_fn = col_fn_Inference
    else:
        model = MatchRetro(**model_arch).to(device).eval()
        collate_fn = col_fn_Inference_matchretro
        if tokenizer.token_to_atom is None:
            raise ValueError(
                "MatchRetro inference requires tokenizer with token_to_atom"
            )

    print(f"[INFO] Loading model weight in {args.checkpoint}")
    weight = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(weight)

    return InferenceRuntime(
        model_type=args.model_type,
        model=model,
        tokenizer=tokenizer,
        model_arch=model_arch,
        device=device,
        use_rxn_class=use_rxn_class,
        collate_fn=collate_fn,
    )


def unpack_inference_batch(model_type, batch):
    if model_type == "matchretro":
        graphs, start_tokens, atom_symbols, raw_infos = batch
    elif model_type == "ualign":
        graphs, start_tokens, raw_infos = batch
        atom_symbols = None
    else:
        raise ValueError(f"Unsupported inference model: {model_type}")
    return graphs, start_tokens, atom_symbols, raw_infos


def run_beam_decode(runtime, batch, args):
    graphs, start_tokens, atom_symbols, raw_infos = unpack_inference_batch(
        runtime.model_type, batch
    )
    answers = beam_search_by_model(
        model_type=runtime.model_type,
        model=runtime.model,
        prod=graphs,
        start_tokens=start_tokens,
        atom_symbols=atom_symbols,
        device=runtime.device,
        tokenizer=runtime.tokenizer,
        beam_size=args.beam_size,
        beam_token=args.beam_token,
        beam_match=args.beam_match,
        max_len=args.max_len,
        end_token="<END>",
        pad_token="<PAD>",
        use_kv_cache=not args.disable_kv_cache,
    )
    return answers, raw_infos


def run_greedy_decode(runtime, batch, args):
    graphs, start_tokens, atom_symbols, raw_infos = unpack_inference_batch(
        runtime.model_type, batch
    )
    answers = greedy_inference_by_model(
        model_type=runtime.model_type,
        model=runtime.model,
        prod=graphs,
        start_tokens=start_tokens,
        atom_symbols=atom_symbols,
        device=runtime.device,
        tokenizer=runtime.tokenizer,
        max_len=args.max_len,
        end_token="<END>",
        pad_token="<PAD>",
        use_kv_cache=not args.disable_kv_cache,
    )
    return answers, raw_infos


def is_cuda_oom_error(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        return "out of memory" in str(exc).lower()
    return False


def normalize_raw_info_list(raw_info_list):
    normalized = []
    for info in raw_info_list:
        if hasattr(info, "to_dict"):
            normalized.append(info.to_dict())
        elif isinstance(info, dict):
            normalized.append(dict(info))
        else:
            normalized.append(info)
    return normalized


def extract_product_infos(raw_info_list):
    products = []
    for info in raw_info_list:
        query = info.get("reactants>reagents>production") \
            if hasattr(info, "get") else None
        if isinstance(query, str) and ">>" in query:
            products.append(query.split(">>", 1)[1].strip())
        else:
            products.append(None)
    return products


def write_oom_batch_context(
    output_dir, output_stem, batch_id, raw_info_list, args
):
    """Persist the inputs for a batch that still OOMs after cache fallback."""
    normalized = normalize_raw_info_list(raw_info_list)
    products = extract_product_infos(normalized)
    fail_path = os.path.join(output_dir, f"{output_stem}_oom_batch.json")
    context = {
        "args": vars(args),
        "batch_id": batch_id,
        "products": products,
        "raw_info_batch": normalized,
    }
    with open(fail_path, "w") as fout:
        json.dump(context, fout, indent=4, ensure_ascii=False)
    return fail_path, products
