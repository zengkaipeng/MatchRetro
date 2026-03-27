import argparse
import json
import pickle
import textwrap

import torch
from torch.utils.data import DataLoader

from model.expalign import ExpAlign
from model.ualign import UAlign
from utils.Dataset import (
    SimpleSeqEvalDataset, col_fn_pretrain, col_fn_pretrain_expalign
)
from utils.tensor_utils import generate_cat_mask, generate_tgt_mask


# Manually edit this list for quick sanity checks.
# No augmentation / no normalization will be applied.
DATA_LIST = [
    "B",
    "Br",
    "B1OC(c2ccccc2)(c2ccccc2)[C@@H]2CCCN12",
    "C12BC(CCC2)CCC1",
    "C1COBO1",
]


def _to_device(device_id: int):
    if (device_id < 0) or (not torch.cuda.is_available()):
        return torch.device("cpu")
    return torch.device(f"cuda:{device_id}")


def _strip_special_tokens(s: str, pad_token: str, end_token: str):
    return s.replace(pad_token, "").replace(end_token, "")


def _format_float_list(values, per_line=12, precision=4):
    if len(values) == 0:
        return "[]"
    items = [f"{x:.{precision}f}" for x in values]
    chunks = [
        ", ".join(items[i: i + per_line])
        for i in range(0, len(items), per_line)
    ]
    if len(chunks) == 1:
        return "[" + chunks[0] + "]"
    return "[\n  " + ",\n  ".join(chunks) + "\n]"


def _build_expalign_inputs(graphs, gt_tokens, tokenizer, pad_token, device):
    pad_idx = tokenizer.token2idx[pad_token]
    tgt_idx, token_atom_idx = tokenizer.encode2d(
        gt_tokens, pad_token=pad_token, return_corr_atom=True
    )
    tgt_idx = torch.LongTensor(tgt_idx).to(device)
    token_atom_idx = torch.LongTensor(token_atom_idx).to(device)

    bs, max_atom = graphs.batch_mask.shape
    idx_place_holder = torch.arange(max_atom, device=device)
    idx_place_holder = idx_place_holder.unsqueeze(0).repeat(bs, 1)

    token_pos = torch.ones_like(token_atom_idx) * -1
    atom_token_mask = token_atom_idx != 0
    token_pos[atom_token_mask] = idx_place_holder[graphs.batch_mask]

    tgt_padding_mask = tgt_idx == pad_idx
    tgt_attn_mask = generate_cat_mask(tgt_idx.shape[1] - 1, device=device)
    return tgt_idx, token_pos, tgt_padding_mask, tgt_attn_mask


def main():
    parser = argparse.ArgumentParser("Fast AE decode for UAlign/ExpAlign")
    parser.add_argument(
        "--model_type",
        type=str,
        default="ualign",
        choices=["ualign", "expalign"],
        help="which model type to run",
    )
    parser.add_argument(
        "--model_arch_path",
        required=True,
        type=str,
        help="json path for model architecture",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=str,
        help="model checkpoint path",
    )
    parser.add_argument(
        "--token_ckpt",
        required=True,
        type=str,
        help="tokenizer pickle path",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="cuda device id, use -1 for cpu",
    )
    parser.add_argument(
        "--bs",
        type=int,
        default=32,
        help="batch size for fast decoding",
    )
    parser.add_argument(
        "--max_len",
        type=int,
        default=256,
        help="max decode length for greedy decode",
    )
    parser.add_argument(
        "--pad_token",
        type=str,
        default="<PAD>",
        help="pad token",
    )
    parser.add_argument(
        "--end_token",
        type=str,
        default="<END>",
        help="end token",
    )
    args = parser.parse_args()
    print(args)

    if len(DATA_LIST) == 0:
        raise ValueError("DATA_LIST is empty, please fill fast_ae_decode.py")

    device = _to_device(args.device)

    with open(args.token_ckpt, "rb") as fin:
        tokenizer = pickle.load(fin)
    with open(args.model_arch_path, "r") as fin:
        model_arch = json.load(fin)

    model_arch = dict(model_arch)
    model_arch["n_words"] = tokenizer.get_token_size()
    if args.model_type == "ualign":
        model = UAlign(**model_arch).to(device).eval()
    else:
        model = ExpAlign(**model_arch).to(device).eval()
        if tokenizer.token_to_atom is None:
            raise ValueError(
                "ExpAlign fast decode requires token_to_atom in tokenizer"
            )

    weight = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(weight)

    pad_idx = tokenizer.token2idx[args.pad_token]
    end_idx = tokenizer.token2idx[args.end_token]

    dataset = SimpleSeqEvalDataset(DATA_LIST)
    collate_fn = (
        col_fn_pretrain if args.model_type == "ualign"
        else col_fn_pretrain_expalign
    )
    loader = DataLoader(
        dataset,
        collate_fn=collate_fn,
        shuffle=False,
        batch_size=args.bs,
        num_workers=0,
    )

    all_results = []
    with torch.no_grad():
        for batch in loader:
            if args.model_type == "ualign":
                graphs, gt_tokens = batch
                atom_syms = None
            else:
                graphs, gt_tokens, atom_syms = batch
            graphs = graphs.to(device)

            # 1) shift-right prediction first
            if args.model_type == "ualign":
                tgt_idx = tokenizer.encode2d(gt_tokens, pad_token=args.pad_token)
                tgt_idx = torch.LongTensor(tgt_idx).to(device)
                tgt_input = tgt_idx[:, :-1]
                tgt_pad_mask, tgt_sub_mask = generate_tgt_mask(
                    tgt_input, pad_idx, device
                )
                token_logits = model(
                    G=graphs,
                    tgt=tgt_input,
                    tgt_mask=tgt_sub_mask,
                    tgt_key_padding_mask=tgt_pad_mask,
                )
            else:
                tgt_idx, token_pos, tgt_pad_mask, tgt_sub_mask = \
                    _build_expalign_inputs(
                        graphs, gt_tokens, tokenizer, args.pad_token, device
                    )
                token_logits, _, _, _ = model(
                    G=graphs,
                    tgt=tgt_idx,
                    token_pos=token_pos,
                    match_valid_mask=torch.zeros_like(
                        token_pos[:, 1:], dtype=torch.bool
                    ),
                    tgt_mask=tgt_sub_mask,
                    tgt_key_padding_mask=tgt_pad_mask,
                )

            shift_logp = torch.log_softmax(token_logits, dim=-1)
            shift_pred = torch.argmax(shift_logp, dim=-1)
            shift_pred_log = shift_logp.gather(
                -1, shift_pred.unsqueeze(-1)
            ).squeeze(-1)
            valid_shift_mask = (tgt_idx[:, 1:] != pad_idx)
            shift_pred = shift_pred.detach().cpu().tolist()
            shift_pred_log = shift_pred_log.detach().cpu()
            valid_shift_mask = valid_shift_mask.detach().cpu()

            # 2) greedy decode
            start_tokens = [x[0] for x in gt_tokens]
            start_ids = torch.LongTensor(
                tokenizer.encode1d(start_tokens)
            ).reshape(-1, 1).to(device)

            if args.model_type == "ualign":
                greedy_ids, greedy_log = model.decode_seq(
                    G=graphs,
                    res=start_ids,
                    padding_idx=pad_idx,
                    end_idx=end_idx,
                    max_len=args.max_len,
                )
            else:
                token_pos = torch.ones_like(start_ids) * -1
                max_memory = graphs.batch_mask.shape[1]
                memory_symbol_idx = tokenizer.encode_atom_2d(
                    atom_syms, max_len=max_memory
                )
                memory_symbol_idx = torch.LongTensor(memory_symbol_idx).to(device)
                greedy_ids, greedy_log, _ = model.decode_seq(
                    G=graphs,
                    res=start_ids,
                    token_pos=token_pos,
                    tokenizer=tokenizer,
                    memory_symbol_idx=memory_symbol_idx,
                    padding_idx=pad_idx,
                    end_idx=end_idx,
                    max_len=args.max_len,
                )
            greedy_ids = greedy_ids.detach().cpu().tolist()
            greedy_log = greedy_log.detach().cpu().tolist()

            for idx in range(len(gt_tokens)):
                gt_smi = "".join(gt_tokens[idx][1:-1])
                shift_smi = tokenizer.decode1d(shift_pred[idx])
                shift_smi = _strip_special_tokens(
                    shift_smi, args.pad_token, args.end_token
                )
                greedy_smi = tokenizer.decode1d(greedy_ids[idx][1:])
                greedy_smi = _strip_special_tokens(
                    greedy_smi, args.pad_token, args.end_token
                )
                shift_log_list = shift_pred_log[idx][
                    valid_shift_mask[idx]
                ].tolist()
                all_results.append({
                    "gt": gt_smi,
                    "shift_smi": shift_smi,
                    "greedy_smi": greedy_smi,
                    "shift_ok": gt_smi == shift_smi,
                    "greedy_ok": gt_smi == greedy_smi,
                    "shift_log_list": shift_log_list,
                    "greedy_sum_log": float(greedy_log[idx]),
                })

    print("\n===== Fast AE Decode Result =====")
    for idx, item in enumerate(all_results):
        gt_wrapped = textwrap.fill(
            item["gt"], width=120, initial_indent="  ", subsequent_indent="  "
        )
        shift_wrapped = textwrap.fill(
            item["shift_smi"],
            width=120,
            initial_indent="  ",
            subsequent_indent="  ",
        )
        greedy_wrapped = textwrap.fill(
            item["greedy_smi"],
            width=120,
            initial_indent="  ",
            subsequent_indent="  ",
        )
        print(f"[Sample {idx}]")
        print(f"- GT ({len(item['gt'])} chars):")
        print(gt_wrapped)
        print(f"- Shift Decode: ok={item['shift_ok']}")
        print(shift_wrapped)
        print("- Shift Log-Logits (per token):")
        print(_format_float_list(item["shift_log_list"]))
        print(
            f"- Greedy Decode: ok={item['greedy_ok']}, "
            f"sum_log_logit={item['greedy_sum_log']:.6f}"
        )
        print(greedy_wrapped)
        print("-" * 80)
    print("=================================")


if __name__ == "__main__":
    main()
