import argparse
import json
import math
import os
import pickle

import torch
from rdkit import Chem
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.expalign import ExpAlign
from model.ualign import UAlign
from utils.Dataset import (
    InferenceDataset2D,
    col_fn_Inference,
    col_fn_Inference_expalign,
)
from utils.chemistry_parse import cano_mol
from utils.data_utils import fix_seed, load_inference_data
from utils.inference_tools import beam_search_expalign, beam_search_ualign


def rerank(predictions):
    logits = {}
    for prediction in predictions:
        sms, logs = prediction["answer"], prediction["logits"]
        for idx, v in enumerate(sms):
            mol = Chem.MolFromSmiles(v)
            if mol is not None:
                out_s = cano_mol(mol)
                logits[out_s] = logits.get(out_s, 0) + math.exp(logs[idx])

    logits = {k: math.log(v + 1e-30) for k, v in logits.items()}
    pred = sorted(list(logits.keys()), key=lambda x: -logits[x])
    scor = [logits[x] for x in pred]
    return {"answer": pred, "logits": scor}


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
        "--write_every", type=int, default=1000,
        help="flush interval for saving intermediate results"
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
    )

    dataset = InferenceDataset2D(
        products=prods,
        raw_infos=rxns,
        aug_time=args.aug_time,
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

    for batch in tqdm(loader):
        if args.model_type == "expalign":
            data, st, atom_syms, rinfo = batch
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

        assert len(answers) % args.aug_time == 0, "aug error"
        for i in range(0, len(answers), args.aug_time):
            tid = i // args.aug_time
            preds = rerank(answers[i: i + args.aug_time])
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
