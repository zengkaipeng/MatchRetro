import argparse
import json
import pickle

import torch
from torch.utils.data import DataLoader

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Inference on one product SMILES")
    parser.add_argument(
        "--model_type",
        default="ualign",
        choices=["ualign", "expalign"],
        help="which model to run for inference",
    )
    parser.add_argument(
        "--product_smiles",
        type=str,
        required=True,
        help="single product SMILES string",
    )
    parser.add_argument(
        "--input_class",
        type=int,
        default=-1,
        help="reaction class id when model arch uses n_class",
    )
    parser.add_argument(
        "--seed", type=int, default=2023, help="random seed"
    )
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
        "--max_len",
        default=500,
        type=int,
        help="max number of generated tokens",
    )
    parser.add_argument(
        "--aug_time",
        default=1,
        type=int,
        help="SMILES augmentation count",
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
        "--num_workers",
        type=int,
        default=0,
        help="num workers for dataloader",
    )
    parser.add_argument(
        "--org_output",
        action="store_true",
        help="keep raw strings for rerank (do not canonicalize/filter invalid)",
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
    parser.add_argument(
        "--output_json",
        type=str,
        default="",
        help="optional json path to save output",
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
    if use_rxn_class and args.input_class < 0:
        raise ValueError(
            "This model requires reaction class, but --input_class was not given."
        )
    if use_rxn_class and args.input_class >= int(model_arch["n_class"]):
        raise ValueError(
            f"--input_class must be in [0, {int(model_arch['n_class']) - 1}]"
        )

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

    rxn_class = args.input_class if use_rxn_class else None
    raw_info = {
        "reactants>reagents>production": f">>{args.product_smiles}",
        "id": 1,
        "class": rxn_class,
        "answer": None,
    }
    dataset = InferenceDataset2D(
        products=[args.product_smiles],
        aug_time=args.aug_time,
        rxn_class=[rxn_class] if use_rxn_class else None,
        raw_infos=[raw_info],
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
        batch_size=1,
        num_workers=args.num_workers,
    )

    batch = next(iter(loader))
    if args.model_type == "expalign":
        if use_explicit_alignment:
            data, st, atom_syms, _ = batch
        else:
            data, st, _ = batch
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
            allow_repeated_memory_match=args.allow_repeated_memory_match,
        )
    else:
        data, st, _ = batch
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

    if len(answers) != args.aug_time:
        raise RuntimeError(
            "Unexpected answer group size: "
            f"{len(answers)} vs aug_time={args.aug_time}"
        )

    merged = rerank_predictions(
        answers,
        rank_compute=args.rank_compute,
        canonicalize=not args.org_output,
        score_alpha=args.score_alpha,
    )
    result = {
        "args": args.__dict__,
        "product_smiles": args.product_smiles,
        "rxn_class": rxn_class,
        "prediction": merged,
        "raw_prediction_group": answers,
    }

    print("[RESULT]")
    print(json.dumps(result, indent=4))
    if args.output_json != "":
        with open(args.output_json, "w") as fout:
            json.dump(result, fout, indent=4)
