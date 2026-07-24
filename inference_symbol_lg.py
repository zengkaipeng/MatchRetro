import argparse
import json
import os
import pickle

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.canonical_align import CanonicalAlign
from model.memory_align_no_matcher import MemoryAlignNoMatcher
from utils.Dataset import InferenceDataset2D, col_fn_Inference
from utils.data_utils import (
    ensure_tokenizer_special_tokens,
    fix_seed,
    get_rxn_special_tokens,
    load_inference_data,
)
from utils.inference_tools import (
    SYMBOL_LG_VARIANT_CANONICAL,
    SYMBOL_LG_VARIANT_CHOICES,
    SYMBOL_LG_VARIANT_MEMORY,
    SYMBOL_LG_VARIANT_MEMORY_SYMBOL,
    beam_search_symbol_lg,
    load_symbol_lg_model_for_inference,
)
from utils.rerank import rerank_predictions
from utils.tokenlizer import DEFAULT_SP


MODEL_VARIANTS = {
    SYMBOL_LG_VARIANT_CANONICAL: CanonicalAlign,
    SYMBOL_LG_VARIANT_MEMORY: MemoryAlignNoMatcher,
    SYMBOL_LG_VARIANT_MEMORY_SYMBOL: MemoryAlignNoMatcher,
}


def validate_inference_settings(model_variant, aug_time):
    if aug_time <= 0:
        raise ValueError("--aug_time must be positive")
    if model_variant == SYMBOL_LG_VARIANT_CANONICAL and aug_time != 1:
        raise ValueError(
            "Canonical symbol/LG inference requires --aug_time 1 because "
            "the model is trained on fixed canonical graph/SMILES pairs."
        )


def _is_cuda_oom_error(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _normalize_raw_info_list(raw_info_list):
    normalized = []
    for info in raw_info_list:
        if hasattr(info, "to_dict"):
            normalized.append(info.to_dict())
        elif isinstance(info, dict):
            normalized.append(dict(info))
        else:
            normalized.append(info)
    return normalized


def _extract_product_infos(raw_info_list):
    products = []
    for info in raw_info_list:
        query = info.get("reactants>reagents>production") \
            if hasattr(info, "get") else None
        products.append(
            query.split(">>", 1)[1].strip()
            if isinstance(query, str) and ">>" in query else None
        )
    return products


def build_parser():
    parser = argparse.ArgumentParser(
        "Inference for canonical/memory symbol-LG ablations"
    )
    parser.add_argument(
        "--model_variant",
        required=True,
        choices=SYMBOL_LG_VARIANT_CHOICES,
    )
    parser.add_argument("--data_path", required=True, type=str)
    parser.add_argument("--model_arch_path", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--token_ckpt", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--seed", default=2023, type=int)
    parser.add_argument("--device", default=-1, type=int)
    parser.add_argument("--bs", default=32, type=int)
    parser.add_argument("--beam_size", default=20, type=int)
    parser.add_argument("--max_len", default=500, type=int)
    parser.add_argument("--aug_time", default=1, type=int)
    parser.add_argument("--start_id", default=1, type=int)
    parser.add_argument("--end_id", default=-1, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--write_every", default=1000, type=int)
    parser.add_argument(
        "--rank_compute",
        default="log_logits",
        choices=("log_logits", "ensemble"),
    )
    parser.add_argument("--score_alpha", default=0.1, type=float)
    parser.add_argument("--disable_kv_cache", action="store_true")
    parser.add_argument("--scilence", action="store_true")
    return parser


def main(args=None):
    args = build_parser().parse_args(args)
    validate_inference_settings(args.model_variant, args.aug_time)
    print(args)

    device = (
        torch.device(f"cuda:{args.device}")
        if torch.cuda.is_available() and args.device >= 0
        else torch.device("cpu")
    )
    fix_seed(args.seed)

    with open(args.token_ckpt, "rb") as fin:
        tokenizer = pickle.load(fin)
    with open(args.model_arch_path) as fin:
        model_arch = dict(json.load(fin))

    use_rxn_class = model_arch.get("n_class") is not None
    special_tokens = DEFAULT_SP | get_rxn_special_tokens(
        model_arch.get("n_class")
    )
    tokenizer = ensure_tokenizer_special_tokens(tokenizer, special_tokens)
    if tokenizer.token_to_atom is None:
        raise ValueError(
            "Symbol/LG inference requires a tokenizer with token_to_atom"
        )
    model_arch["n_words"] = tokenizer.get_token_size()

    model_cls = MODEL_VARIANTS[args.model_variant]
    print(
        f"[INFO] Loading {args.model_variant} symbol/LG checkpoint "
        f"from {args.checkpoint}"
    )
    model = load_symbol_lg_model_for_inference(
        model_cls=model_cls,
        model_arch=model_arch,
        checkpoint=args.checkpoint,
        device=device,
        model_variant=args.model_variant,
    )

    products, classes, reactions, start_id, end_id = load_inference_data(
        args.data_path,
        verbose=not args.scilence,
        start_id=args.start_id,
        end_id=args.end_id,
        return_range=True,
        require_class=use_rxn_class,
        num_class=model_arch.get("n_class"),
    )
    dataset = InferenceDataset2D(
        products=products,
        raw_infos=reactions,
        aug_time=args.aug_time,
        rxn_class=classes if use_rxn_class else None,
    )
    loader = DataLoader(
        dataset,
        collate_fn=col_fn_Inference,
        shuffle=False,
        batch_size=args.bs,
        num_workers=args.num_workers,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(
        args.output_dir, f"{start_id}-{end_id}.json"
    )
    args.resolved_model_variant = args.model_variant
    output_infos = []
    write_counter = 0

    for batch_id, (graphs, start_tokens, raw_infos) in enumerate(
        tqdm(loader, disable=args.scilence)
    ):
        try:
            answers = beam_search_symbol_lg(
                model=model,
                prod=graphs,
                start_tokens=start_tokens,
                device=device,
                tokenizer=tokenizer,
                beam_size=args.beam_size,
                max_len=args.max_len,
                use_kv_cache=not args.disable_kv_cache,
            )
        except Exception as exc:
            if not _is_cuda_oom_error(exc):
                raise
            failed_infos = _normalize_raw_info_list(raw_infos)
            failed_products = _extract_product_infos(failed_infos)
            failure_path = os.path.join(
                args.output_dir, f"{start_id}-{end_id}_oom_batch.json"
            )
            with open(failure_path, "w") as fout:
                json.dump(
                    {
                        "args": args.__dict__,
                        "batch_id": batch_id,
                        "products": failed_products,
                        "raw_info_batch": failed_infos,
                    },
                    fout,
                    indent=4,
                    ensure_ascii=False,
                )
            raise SystemExit(
                "CUDA OOM remained after the automatic non-KV retry; "
                f"batch details were written to {failure_path}"
            ) from exc

        if len(answers) % args.aug_time != 0:
            raise RuntimeError("inference augmentation output count mismatch")
        for offset in range(0, len(answers), args.aug_time):
            raw_index = offset // args.aug_time
            predictions = rerank_predictions(
                answers[offset: offset + args.aug_time],
                rank_compute=args.rank_compute,
                canonicalize=True,
                score_alpha=args.score_alpha,
            )
            raw_info = raw_infos[raw_index]
            output_infos.append({
                "query": raw_info["reactants>reagents>production"],
                "idx": raw_info["id"],
                "rxn_class": raw_info.get("class"),
                "prediction": predictions,
                "answer": raw_info["answer"],
            })

        write_counter += len(answers) // args.aug_time
        if write_counter >= args.write_every:
            write_counter %= args.write_every
            with open(output_path, "w") as fout:
                json.dump(
                    {"args": args.__dict__, "answer": output_infos},
                    fout,
                    indent=4,
                )

    with open(output_path, "w") as fout:
        json.dump(
            {"args": args.__dict__, "answer": output_infos},
            fout,
            indent=4,
        )


if __name__ == "__main__":
    main()
