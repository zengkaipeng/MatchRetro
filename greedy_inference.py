import argparse
import json
import os
import pickle

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.expalign import ExpAlign
from model.ualign import UAlign
from utils.Dataset import (
    InferenceDataset2D,
    col_fn_Inference,
    col_fn_Inference_expalign,
)
from utils.data_utils import (
    ensure_tokenizer_special_tokens,
    fix_seed,
    get_rxn_special_tokens,
    load_inference_data,
)
from utils.inference_tools import (
    greedy_inference_expalign,
    greedy_inference_ualign,
)
from utils.tokenlizer import DEFAULT_SP


def _is_cuda_oom_error(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        return "out of memory" in str(exc).lower()
    return False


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
        query = None
        if hasattr(info, "get"):
            query = info.get("reactants>reagents>production", None)
        if isinstance(query, str) and ">>" in query:
            products.append(query.split(">>", 1)[1].strip())
        else:
            products.append(None)
    return products


def _format_output_records(answers, raw_infos):
    if len(answers) != len(raw_infos):
        raise RuntimeError(
            "Greedy answer count does not match input count: "
            f"{len(answers)} vs {len(raw_infos)}"
        )

    return [
        {
            "query": info["reactants>reagents>production"],
            "idx": info["id"],
            "rxn_class": info.get("class", None),
            "prediction": {"answer": answer},
            "answer": info["answer"],
        }
        for answer, info in zip(answers, raw_infos)
    ]


def main():
    parser = argparse.ArgumentParser("Greedy inference for UAlign/ExpAlign")
    parser.add_argument(
        "--model_type",
        default="ualign",
        choices=["ualign", "expalign"],
        help="which model to run for inference",
    )
    parser.add_argument(
        "--data_path",
        required=True,
        type=str,
        help="csv path containing inference reactions",
    )
    parser.add_argument("--seed", type=int, default=2023, help="random seed")
    parser.add_argument("--device", default=-1, type=int, help="cuda device id")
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
        "--max_len",
        default=500,
        type=int,
        help="max number of generated tokens",
    )
    parser.add_argument(
        "--bs", type=int, default=32, help="batch size for inference"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="num workers for dataloader",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="folder for output json",
    )
    parser.add_argument(
        "--start_id",
        default=1,
        type=int,
        help="start row id (1-based, inclusive)",
    )
    parser.add_argument(
        "--end_id",
        default=-1,
        type=int,
        help="end row id (1-based, inclusive), negative means all",
    )
    parser.add_argument(
        "--disable_kv_cache",
        action="store_true",
        help="disable KV cache in decoding and recompute decoder states each step",
    )
    parser.add_argument(
        "--write_every",
        type=int,
        default=1000,
        help="flush interval for saving intermediate results",
    )
    args = parser.parse_args()
    print(args)

    if not torch.cuda.is_available() or args.device < 0:
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.device}")

    fix_seed(args.seed)
    with open(args.token_ckpt, "rb") as fin:
        tokenizer = pickle.load(fin)
    with open(args.model_arch_path) as fin:
        model_arch = json.load(fin)
    model_arch = dict(model_arch)
    use_rxn_class = model_arch.get("n_class", None) is not None
    sp_token = DEFAULT_SP | get_rxn_special_tokens(model_arch.get("n_class", None))
    tokenizer = ensure_tokenizer_special_tokens(tokenizer, sp_token)
    model_arch["n_words"] = tokenizer.get_token_size()

    if args.model_type == "ualign":
        model = UAlign(**model_arch).to(device).eval()
    else:
        model = ExpAlign(**model_arch).to(device).eval()
        if tokenizer.token_to_atom is None:
            raise ValueError(
                "ExpAlign inference requires tokenizer with token_to_atom"
            )

    print(f"[INFO] Loading model weight in {args.checkpoint}")
    weight = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(weight)

    print("[INFO] padding index", tokenizer.token2idx["<PAD>"])
    print("[INFO] end_idx", tokenizer.token2idx["<END>"])

    prods, clas, rxns, si, ei = load_inference_data(
        args.data_path,
        verbose=True,
        start_id=args.start_id,
        end_id=args.end_id,
        return_range=True,
        require_class=use_rxn_class,
        num_class=model_arch.get("n_class", None),
    )

    dataset = InferenceDataset2D(
        products=prods,
        raw_infos=rxns,
        aug_time=1,
        rxn_class=clas if use_rxn_class else None,
    )
    collate_fn = (
        col_fn_Inference_expalign
        if args.model_type == "expalign"
        else col_fn_Inference
    )
    loader = DataLoader(
        dataset,
        collate_fn=collate_fn,
        shuffle=False,
        batch_size=args.bs,
        num_workers=args.num_workers,
    )

    out_infos, write_counter = [], 0
    os.makedirs(args.output_dir, exist_ok=True)
    out_name = os.path.join(args.output_dir, f"{si}-{ei}.json")

    for batch_id, batch in enumerate(tqdm(loader)):
        raw_infos = []
        try:
            if args.model_type == "expalign":
                data, start_tokens, atom_symbols, raw_infos = batch
                answers = greedy_inference_expalign(
                    model=model,
                    prod=data,
                    start_tokens=start_tokens,
                    atom_symbols=atom_symbols,
                    device=device,
                    tokenizer=tokenizer,
                    max_len=args.max_len,
                    end_token="<END>",
                    pad_token="<PAD>",
                    use_kv_cache=not args.disable_kv_cache,
                )
            else:
                data, start_tokens, raw_infos = batch
                answers = greedy_inference_ualign(
                    model=model,
                    prod=data,
                    start_tokens=start_tokens,
                    device=device,
                    tokenizer=tokenizer,
                    max_len=args.max_len,
                    end_token="<END>",
                    pad_token="<PAD>",
                    use_kv_cache=not args.disable_kv_cache,
                )
        except Exception as exc:
            if not _is_cuda_oom_error(exc):
                raise

            fail_infos = _normalize_raw_info_list(raw_infos)
            fail_products = _extract_product_infos(fail_infos)
            fail_path = os.path.join(
                args.output_dir, f"{si}-{ei}_oom_batch.json"
            )
            fail_ctx = {
                "args": args.__dict__,
                "batch_id": batch_id,
                "products": fail_products,
                "raw_info_batch": fail_infos,
            }
            with open(fail_path, "w") as fout:
                json.dump(fail_ctx, fout, indent=4, ensure_ascii=False)

            print(
                "[FATAL] CUDA OOM remains after KV-cache fallback. "
                f"Batch raw info written to {fail_path}"
            )
            raise SystemExit(1) from exc

        batch_records = _format_output_records(answers, raw_infos)
        out_infos.extend(batch_records)
        write_counter += len(batch_records)
        if write_counter >= args.write_every:
            write_counter %= args.write_every
            with open(out_name, "w") as fout:
                json.dump(
                    {"args": args.__dict__, "answer": out_infos},
                    fout,
                    indent=4,
                )

    with open(out_name, "w") as fout:
        json.dump({"args": args.__dict__, "answer": out_infos}, fout, indent=4)


if __name__ == "__main__":
    main()
