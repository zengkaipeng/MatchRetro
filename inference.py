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
from utils.tokenlizer import DEFAULT_SP
from utils.inference_tools import (
    EXPALIGN_MODE_AUTO,
    EXPALIGN_MODE_CHOICES,
    EXPALIGN_MODE_MATCH_AUX,
    beam_search_expalign,
    beam_search_ualign,
    load_model_for_inference,
)
from utils.rerank import rerank_predictions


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Unified Inference for UAlign/ExpAlign")
    parser.add_argument(
        "--model_type",
        default="ualign",
        choices=["ualign", "expalign"],
        help="which model to run for inference",
    )
    parser.add_argument(
        "--data_path", required=True, type=str,
        help="csv path containing inference reactions"
    )
    parser.add_argument(
        "--seed", type=int, default=2023, help="random seed"
    )
    parser.add_argument(
        "--device", default=-1, type=int, help="cuda device id"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="checkpoint path"
    )
    parser.add_argument(
        "--model_arch_path", required=True, type=str,
        help="json path of model architecture"
    )
    parser.add_argument(
        "--token_ckpt", type=str, required=True,
        help="tokenizer checkpoint path"
    )
    parser.add_argument(
        "--max_len", default=500, type=int,
        help="max number of generated tokens"
    )
    parser.add_argument(
        "--bs", type=int, default=32, help="batch size for inference"
    )
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help="num workers for dataloader"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="folder for output json"
    )
    parser.add_argument(
        "--start_id", default=1, type=int,
        help="start row id (1-based, inclusive)"
    )
    parser.add_argument(
        "--end_id", default=-1, type=int,
        help="end row id (1-based, inclusive), negative means all"
    )
    parser.add_argument(
        "--aug_time", default=1, type=int,
        help="smiles augmentation count per sample"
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
        help="ExpAlign token beam size; None means using beam_size",
    )
    parser.add_argument(
        "--beam_match",
        type=int,
        default=5,
        help="beam size for ExpAlign match-position decoding",
    )
    parser.add_argument(
        "--disable_kv_cache",
        action="store_true",
        help="disable KV cache in decoding and recompute decoder states each step",
    )
    parser.add_argument(
        "--expalign_mode",
        choices=EXPALIGN_MODE_CHOICES,
        default=EXPALIGN_MODE_AUTO,
        help="ExpAlign decoder mode; auto reads the checkpoint marker",
    )
    parser.add_argument(
        "--match_as_aux_loss",
        action="store_true",
        help="deprecated alias for --expalign_mode match_aux",
    )
    parser.add_argument(
        "--write_every", type=int, default=1000,
        help="flush interval for saving intermediate results"
    )
    parser.add_argument(
        "--rank_compute",
        type=str,
        default="log_logits",
        choices=["log_logits", "ensemble"],
        help=(
            "how to combine augmented predictions: "
            "log_logits sums probabilities, ensemble uses reciprocal-rank "
            "voting after per-augmentation canonical merging"
        ),
    )
    parser.add_argument(
        "--score_alpha",
        type=float,
        default=0.1,
        help="alpha used by ensemble reciprocal-rank scoring",
    )
    parser.add_argument(
        "--scilence",
        action="store_true",
        help="disable inference progress bars",
    )
    parser.add_argument(
        "--allow_repeated_memory_match",
        action="store_true",
        help=(
            "allow a product-memory node to be matched more than once while "
            "retaining element and padding masks"
        ),
    )
    parser.add_argument(
        "--disable_memory_dfs_pe",
        action="store_true",
        help=(
            "disable DFS-order positional encoding on encoder memory only; "
            "decoder matched-index positional encoding remains enabled"
        ),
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

    if args.model_type != "expalign" and (
        args.allow_repeated_memory_match or args.disable_memory_dfs_pe
    ):
        raise ValueError(
            "memory-match and memory-DFS-PE switches only apply to ExpAlign"
        )
    if args.model_type == "expalign":
        if args.disable_memory_dfs_pe:
            model_arch["with_memory_dfs_pe"] = False
        else:
            model_arch.setdefault("with_memory_dfs_pe", True)

    requested_expalign_mode = args.expalign_mode
    if args.match_as_aux_loss:
        if requested_expalign_mode not in (
            EXPALIGN_MODE_AUTO, EXPALIGN_MODE_MATCH_AUX
        ):
            raise ValueError(
                "--match_as_aux_loss conflicts with --expalign_mode full"
            )
        requested_expalign_mode = EXPALIGN_MODE_MATCH_AUX

    print(f"[INFO] Loading model weight in {args.checkpoint}")

    if args.model_type == "ualign":
        if requested_expalign_mode != EXPALIGN_MODE_AUTO:
            raise ValueError("--expalign_mode only applies to ExpAlign")
        model, resolved_mode, legacy_checkpoint = load_model_for_inference(
            UAlign, model_arch, args.checkpoint, device
        )
    else:
        model, resolved_mode, legacy_checkpoint = load_model_for_inference(
            ExpAlign,
            model_arch,
            args.checkpoint,
            device,
            expalign_mode=requested_expalign_mode,
        )
        if (
            resolved_mode != EXPALIGN_MODE_MATCH_AUX
            and tokenizer.token_to_atom is None
        ):
            raise ValueError(
                "ExpAlign inference requires tokenizer with token_to_atom"
            )
        print(
            f"[INFO] Resolved ExpAlign mode: {resolved_mode}"
            + (" (legacy checkpoint)" if legacy_checkpoint else "")
        )
        if resolved_mode == EXPALIGN_MODE_MATCH_AUX:
            print(
                "[INFO] Token-only decoding uses beam_size; "
                "beam_token and beam_match are ignored."
            )

    args.resolved_expalign_mode = resolved_mode
    args.match_as_aux_loss = resolved_mode == EXPALIGN_MODE_MATCH_AUX
    args.memory_dfs_pe_enabled = bool(
        model_arch.get("with_memory_dfs_pe", True)
    )
    if args.allow_repeated_memory_match and args.match_as_aux_loss:
        raise ValueError(
            "--allow_repeated_memory_match requires full explicit-alignment "
            "inference"
        )

    print("[INFO] padding index", tokenizer.token2idx["<PAD>"])
    print("[INFO] end_idx", tokenizer.token2idx["<END>"])

    prods, clas, rxns, si, ei = load_inference_data(
        args.data_path,
        verbose=not args.scilence,
        start_id=args.start_id,
        end_id=args.end_id,
        return_range=True,
        require_class=use_rxn_class,
        num_class=model_arch.get("n_class", None),
    )

    dataset = InferenceDataset2D(
        products=prods,
        raw_infos=rxns,
        aug_time=args.aug_time,
        rxn_class=clas if use_rxn_class else None,
    )
    use_explicit_alignment = (
        args.model_type == "expalign"
        and resolved_mode != EXPALIGN_MODE_MATCH_AUX
    )
    collate_fn = (
        col_fn_Inference_expalign
        if use_explicit_alignment else col_fn_Inference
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

    for batch_id, batch in enumerate(tqdm(loader, disable=args.scilence)):
        try:
            if args.model_type == "expalign":
                if use_explicit_alignment:
                    data, st, atom_syms, rinfo = batch
                else:
                    data, st, rinfo = batch
                    atom_syms = None
                answers = beam_search_expalign(
                    model=model,
                    prod=data,
                    start_tokens=st,
                    atom_symbols=atom_syms,
                    device=device,
                    tokenizer=tokenizer,
                    beam_size=args.beam_size,
                    beam_token=args.beam_token,
                    beam_match=args.beam_match,
                    max_len=args.max_len,
                    end_token="<END>",
                    pad_token="<PAD>",
                    use_kv_cache=not args.disable_kv_cache,
                    allow_repeated_memory_match=(
                        args.allow_repeated_memory_match
                    ),
                )
            else:
                data, st, rinfo = batch
                answers = beam_search_ualign(
                    model=model,
                    prod=data,
                    start_tokens=st,
                    device=device,
                    tokenizer=tokenizer,
                    beam_size=args.beam_size,
                    max_len=args.max_len,
                    end_token="<END>",
                    pad_token="<PAD>",
                    use_kv_cache=not args.disable_kv_cache,
                )
        except Exception as exc:
            if not _is_cuda_oom_error(exc):
                raise

            fail_infos = _normalize_raw_info_list(rinfo)
            fail_products = _extract_product_infos(fail_infos)
            fail_path = os.path.join(args.output_dir, f"{si}-{ei}_oom_batch.json")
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
            print("[FATAL] Product list for manual verification:")
            for prod in fail_products:
                print(prod)
            raise SystemExit(1) from exc

        assert len(answers) % args.aug_time == 0, "aug error"
        for i in range(0, len(answers), args.aug_time):
            tid = i // args.aug_time
            preds = rerank_predictions(
                answers[i: i + args.aug_time],
                rank_compute=args.rank_compute,
                canonicalize=True,
                score_alpha=args.score_alpha,
            )
            out_infos.append({
                "query": rinfo[tid]["reactants>reagents>production"],
                "idx": rinfo[tid]["id"],
                "rxn_class": rinfo[tid].get("class", None),
                "prediction": preds,
                "answer": rinfo[tid]["answer"],
            })

        write_counter += len(answers) // args.aug_time
        if write_counter >= args.write_every:
            write_counter %= args.write_every
            with open(out_name, "w") as fout:
                json.dump({"args": args.__dict__, "answer": out_infos}, fout, indent=4)

    with open(out_name, "w") as fout:
        json.dump({"args": args.__dict__, "answer": out_infos}, fout, indent=4)
