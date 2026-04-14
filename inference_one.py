import argparse
import json
import math
import pickle

import torch
from rdkit import Chem
from torch.utils.data import DataLoader

from model.expalign import ExpAlign
from model.ualign import UAlign
from utils.Dataset import (
    InferenceDataset2D,
    col_fn_Inference,
    col_fn_Inference_expalign,
)
from utils.chemistry_parse import cano_mol
from utils.data_utils import fix_seed
from utils.inference_tools import beam_search_expalign, beam_search_ualign


def merge_predictions(predictions, canonicalize=True):
    logits = {}
    for prediction in predictions:
        sms, logs = prediction["answer"], prediction["logits"]
        for idx, smi in enumerate(sms):
            if canonicalize:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                smi = cano_mol(mol)
            logits[smi] = logits.get(smi, 0.0) + math.exp(logs[idx])

    logits = {k: math.log(v + 1e-30) for k, v in logits.items()}
    pred = sorted(list(logits.keys()), key=lambda x: -logits[x])
    scor = [logits[x] for x in pred]
    return {"answer": pred, "logits": scor}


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
        "--output_json",
        type=str,
        default="",
        help="optional json path to save output",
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
    model_arch["n_words"] = tokenizer.get_token_size()
    use_rxn_class = model_arch.get("n_class", None) is not None
    if use_rxn_class and args.input_class < 0:
        raise ValueError(
            "This model requires reaction class, but --input_class was not given."
        )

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
    collate_fn = (
        col_fn_Inference_expalign
        if args.model_type == "expalign"
        else col_fn_Inference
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
        data, st, atom_syms, _ = batch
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

    merged = merge_predictions(answers, canonicalize=not args.org_output)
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
