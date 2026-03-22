import argparse
import json
import os
import pickle
import time

import torch
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader

from model.expalign import ExpAlign
from utils.Dataset import (
    SimpleSeqEvalDataset, TransDataset, col_fn_pretrain_expalign
)
from utils.data_utils import (
    check_early_stop, fix_seed, load_moles, load_tokenizer_from_json
)
from utils.training import eval_expalign_ae, train_expalign_ae


def create_log_model(args, model_type=None):
    ts_x = args.log_name if args.log_name != "" else str(time.time())
    if model_type is not None:
        detail_log_folder = os.path.join(args.base_log, model_type, ts_x)
    else:
        detail_log_folder = os.path.join(args.base_log, ts_x)
    os.makedirs(detail_log_folder, exist_ok=True)

    detail_log_dir = os.path.join(detail_log_folder, "log.json")
    detail_model_dir = os.path.join(detail_log_folder, "mod.pth")
    token_path = os.path.join(detail_log_folder, "token.pkl")
    return detail_log_dir, detail_model_dir, token_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser("ExpAlign AE Training")
    parser.add_argument(
        "--train_data_path", required=True, type=str,
        help="single csv file path containing training reactions"
    )
    parser.add_argument(
        "--valid_data_path", required=True, type=str,
        help="json path containing validation smiles"
    )
    parser.add_argument(
        "--model_arch_path", required=True, type=str,
        help="json path containing ExpAlign architecture config"
    )
    parser.add_argument("--seed", type=int, default=2023, help="random seed")
    parser.add_argument("--bs", type=int, default=512, help="batch size")
    parser.add_argument("--epoch", type=int, default=200, help="max epoch")
    parser.add_argument(
        "--early_stop", default=10, type=int,
        help="early stop window size (effective when >=5)"
    )
    parser.add_argument("--device", default=-1, type=int, help="cuda device id")
    parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")
    parser.add_argument(
        "--base_log", default="log_expaling_ae", type=str,
        help="base directory for logs/checkpoints"
    )
    parser.add_argument(
        "--token_path", type=str, default="",
        help="json token file path (used when not loading tokenizer checkpoint)"
    )
    parser.add_argument(
        "--checkpoint", type=str, default="",
        help="model checkpoint path to resume from"
    )
    parser.add_argument(
        "--token_ckpt", type=str, default="",
        help="tokenizer checkpoint path (required with --checkpoint)"
    )
    parser.add_argument(
        "--lrgamma", type=float, default=1,
        help="gamma for ExponentialLR scheduler"
    )
    parser.add_argument("--warmup", type=int, default=4, help="warmup epochs")
    parser.add_argument(
        "--kill_protect",
        type=int,
        default=0,
        help="minimum epoch index to enable early-stop checking",
    )
    parser.add_argument("--num_worker", type=int, default=0, help="dataloader workers")
    parser.add_argument(
        "--log_name", type=str, default="",
        help="custom log folder name (defaults to timestamp)"
    )
    args = parser.parse_args()
    args.kill_protect = max(args.kill_protect, args.warmup)
    print(args)

    with open(args.model_arch_path) as fin:
        model_arch = json.load(fin)

    if args.checkpoint != "":
        assert args.token_ckpt != "", "require token_ckpt when checkpoint is given"
        with open(args.token_ckpt, "rb") as fin:
            tokenizer = pickle.load(fin)
    else:
        assert args.token_path != "", "file containing all tokens are required"
        tokenizer = load_tokenizer_from_json(
            args.token_path, require_token_to_atom=True
        )

    model_arch = dict(model_arch)
    model_arch["n_words"] = tokenizer.get_token_size()

    log_dir, model_dir, token_dir = create_log_model(
        args, model_arch.get("model", None)
    )

    if not torch.cuda.is_available() or args.device < 0:
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.device}")

    fix_seed(args.seed)
    train_moles, train_reacts = load_moles(
        args.train_data_path, part=None, verbose=True
    )
    train_set = TransDataset(train_moles, train_reacts)

    with open(args.valid_data_path) as fin:
        test_set = SimpleSeqEvalDataset(json.load(fin))

    train_loader = DataLoader(
        train_set,
        collate_fn=col_fn_pretrain_expalign,
        batch_size=args.bs,
        shuffle=True,
        num_workers=args.num_worker,
    )
    test_loader = DataLoader(
        test_set,
        collate_fn=col_fn_pretrain_expalign,
        batch_size=args.bs,
        shuffle=False,
        num_workers=args.num_worker,
    )

    model = ExpAlign(**model_arch).to(device)
    model.cls_layer.requires_grad_(False)
    model.lg_rep.requires_grad_(False)
    if args.checkpoint != "":
        weight = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(weight)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    lr_scher = ExponentialLR(optimizer, args.lrgamma)
    best_cov, best_ep = None, None

    log_info = {
        "args": args.__dict__,
        "model_arch": model_arch,
        "train_loss": [],
        "test_metric": [],
    }
    with open(log_dir, "w") as fout:
        json.dump(log_info, fout, indent=4)
    with open(token_dir, "wb") as fout:
        pickle.dump(tokenizer, fout)

    for ep in range(args.epoch):
        print(f"[INFO] training at epoch {ep + 1}")
        loss = train_expalign_ae(
            loader=train_loader,
            model=model,
            optimizer=optimizer,
            tokenizer=tokenizer,
            device=device,
            pad="<PAD>",
            unk="<UNK>",
            warmup=(ep < args.warmup),
        )
        log_info["train_loss"].append(loss)

        test_acc = eval_expalign_ae(
            loader=test_loader,
            model=model,
            tokenizer=tokenizer,
            device=device,
            pad="<PAD>",
            end="<END>",
            unk="<UNK>",
        )
        log_info["test_metric"].append(test_acc)

        print("[TRAIN]", log_info["train_loss"][-1])
        print("[TEST]", log_info["test_metric"][-1])

        if ep >= args.warmup:
            lr_scher.step()
            print("[Lr]", lr_scher.get_last_lr())

        with open(log_dir, "w") as fout:
            json.dump(log_info, fout, indent=4)

        if best_cov is None or test_acc > best_cov:
            best_cov, best_ep = test_acc, ep
            torch.save(model.state_dict(), model_dir)

        if (
            args.early_stop >= 5
            and ep + 1 >= max(args.kill_protect, args.early_stop)
        ):
            if check_early_stop(log_info["test_metric"][-args.early_stop:]):
                break

    print("[BEST RECON EP]", best_ep)
    print("[BEST RECON]", log_info["test_metric"][best_ep])
