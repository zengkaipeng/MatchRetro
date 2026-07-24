import argparse
import json
import os
import pickle
import time

import torch
import torch.distributed as torch_dist
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from model.expalign import ExpAlign
from utils.Dataset import (
    SimpleSeqEvalDataset,
    TransDataset,
    col_fn_pretrain_expalign,
)
from utils.data_utils import (
    ensure_tokenizer_special_tokens,
    fix_seed,
    get_rxn_special_tokens,
    load_moles,
    load_tokenizer_from_json,
    should_early_stop_by_best_epoch,
)
from utils.tokenlizer import DEFAULT_SP
from utils.distributed_utils import (
    cleanup_distributed,
    init_distributed_from_env,
    resolve_shared_run_name,
)
from utils.training import eval_expalign_ae_ddp, train_expalign_ae_ddp


def create_log_model(args, model_type=None, run_name=None):
    ts_x = (
        run_name
        if run_name is not None
        else (args.log_name if args.log_name != "" else str(time.time()))
    )
    if model_type is not None:
        detail_log_folder = os.path.join(args.base_log, model_type, ts_x)
    else:
        detail_log_folder = os.path.join(args.base_log, ts_x)
    os.makedirs(detail_log_folder, exist_ok=True)
    detail_log_dir = os.path.join(detail_log_folder, "log.json")
    detail_model_dir = os.path.join(detail_log_folder, "model.pth")
    token_path = os.path.join(detail_log_folder, "token.pkl")
    return detail_log_dir, detail_model_dir, token_path


def main_worker(args, tokenizer, model_arch):
    device, verbose = init_distributed_from_env(args)
    print(
        f"[INFO][local_rank={args.local_rank}, gloval_rank={args.rank}] "
        "Starting torchrun worker"
    )
    show_progress = verbose and (not args.scilence)
    worker_idx = args.local_rank
    if verbose:
        print(args)

    try:
        run_name = resolve_shared_run_name(args.log_name)
        log_dir, model_dir, token_dir = create_log_model(
            args, model_arch.get("model", None), run_name
        )

        train_moles, train_reac = load_moles(
            args.train_data_path, part=None, verbose=show_progress
        )
        with open(args.valid_data_path) as fin:
            valid_smiles = json.load(fin)

        train_set = TransDataset(
            train_moles,
            train_reac,
            smiles_aug_prob=args.smiles_aug_prob,
        )
        test_set = SimpleSeqEvalDataset(valid_smiles)

        train_sampler = DistributedSampler(train_set, shuffle=True)
        test_sampler = DistributedSampler(test_set, shuffle=False)

        train_loader = DataLoader(
            train_set,
            collate_fn=col_fn_pretrain_expalign,
            batch_size=args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=train_sampler,
            num_workers=args.num_workers,
        )
        test_loader = DataLoader(
            test_set,
            collate_fn=col_fn_pretrain_expalign,
            batch_size=args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=test_sampler,
            num_workers=args.num_workers,
        )

        model = ExpAlign(**model_arch).to(device)
        model.cls_layer.requires_grad_(False)
        model.lg_rep.requires_grad_(False)
        if args.checkpoint != "":
            weight = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(weight)

        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[worker_idx],
            output_device=worker_idx,
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        lr_scher = ExponentialLR(optimizer, args.lrgamma)
        best_metric, best_ep = None, None
        metric_best_val = {"trans_acc": -1.0, "token_acc": -1.0}
        metric_best_ep = {k: -1 for k in metric_best_val.keys()}

        log_info = {
            "args": args.__dict__,
            "model_arch": model_arch,
            "train_loss": [],
            "test_metric": [],
        }

        if verbose:
            with open(log_dir, "w") as fout:
                json.dump(log_info, fout, indent=4)
            with open(token_dir, "wb") as fout:
                pickle.dump(tokenizer, fout)

        for ep in range(args.epoch):
            if verbose:
                print(f"[INFO] training at epoch {ep + 1}")

            train_sampler.set_epoch(ep)
            loss = train_expalign_ae_ddp(
                loader=train_loader,
                model=model,
                optimizer=optimizer,
                tokenizer=tokenizer,
                device=device,
                pad_token="<PAD>",
                unk="<UNK>",
                warmup=(ep < args.warmup),
                verbose=show_progress,
                weight_match=args.weight_match,
                grad_accum_steps=args.grad_accum_steps,
            )
            test_results = eval_expalign_ae_ddp(
                loader=test_loader,
                model=model,
                tokenizer=tokenizer,
                device=device,
                pad_token="<PAD>",
                end_token="<END>",
                unk_token="<UNK>",
                verbose=show_progress,
            )

            torch_dist.barrier()
            loss.all_reduct(device)
            test_results.all_reduct(device)

            log_info["train_loss"].append(loss.get_all_value_dict())
            log_info["test_metric"].append(test_results.get_all_value_dict())

            if verbose:
                print("[TRAIN]", log_info["train_loss"][-1])
                print("[TEST]", log_info["test_metric"][-1])
                test_tacc = log_info["test_metric"][-1]["trans_acc"]
                test_tok = log_info["test_metric"][-1]["token_acc"]

                with open(log_dir, "w") as fout:
                    json.dump(log_info, fout, indent=4)
                this_metric = (test_tacc, test_tok)
                if best_metric is None or this_metric > best_metric:
                    best_metric, best_ep = this_metric, ep
                    torch.save(model.module.state_dict(), model_dir)

            for k, v in log_info["test_metric"][-1].items():
                if v > metric_best_val[k]:
                    metric_best_val[k] = v
                    metric_best_ep[k] = ep

            if ep >= args.warmup:
                lr_scher.step()
                if verbose:
                    print("[INFO] last_lr:", lr_scher.get_last_lr())

            if (
                args.early_stop >= 5
                and ep + 1 >= max(args.kill_protect, args.early_stop)
            ):
                if should_early_stop_by_best_epoch(
                    metric_best_ep, ep, args.early_stop
                ):
                    print(f"[INFO {worker_idx}] early_stop_break")
                    break

        if verbose:
            print("[BEST EP]", best_ep)
            print("[BEST TEST]", log_info["test_metric"][best_ep])
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("ExpAlign AE Training DDP")
    parser.add_argument(
        "--train_data_path",
        required=True,
        type=str,
        help="single csv file path containing training reactions",
    )
    parser.add_argument(
        "--valid_data_path",
        required=True,
        type=str,
        help="json path containing validation smiles",
    )
    parser.add_argument(
        "--model_arch_path",
        required=True,
        type=str,
        help="json path containing ExpAlign architecture config",
    )
    parser.add_argument("--seed", type=int, default=2025, help="random seed")
    parser.add_argument("--bs", type=int, default=512, help="batch size per process")
    parser.add_argument("--epoch", type=int, default=200, help="max epoch")
    parser.add_argument(
        "--early_stop",
        default=10,
        type=int,
        help="early stop window size (effective when >=5)",
    )
    parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")
    parser.add_argument(
        "--smiles_aug_prob",
        type=float,
        default=1.0,
        help=(
            "SMILES traversal-randomization probability for Stage-I training; "
            "random molecule concatenation remains enabled"
        ),
    )
    parser.add_argument(
        "--weight_match",
        type=float,
        default=1.0,
        help="weight for match loss in stage-I (AE) training",
    )
    parser.add_argument(
        "--match_as_aux_loss",
        action="store_true",
        help=(
            "train matching as an auxiliary objective without decoder-side "
            "symbol, LG, or matched-position embeddings"
        ),
    )
    parser.add_argument(
        "--base_log",
        default="log_expalign_ae",
        type=str,
        help="base directory for logs/checkpoints",
    )
    parser.add_argument(
        "--token_path",
        type=str,
        default="",
        help="json token file path (used when not loading tokenizer checkpoint)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="model checkpoint path to resume from",
    )
    parser.add_argument(
        "--token_ckpt",
        type=str,
        default="",
        help="tokenizer checkpoint path (required with --checkpoint)",
    )
    parser.add_argument(
        "--num_class",
        type=int,
        default=-1,
        help=(
            "if > 0, append <RXN>_{0} ... <RXN>_{num_class-1} into the "
            "Stage-I tokenizer for Stage-II compatibility"
        ),
    )
    parser.add_argument(
        "--lrgamma",
        type=float,
        default=1,
        help="gamma for ExponentialLR scheduler",
    )
    parser.add_argument("--warmup", type=int, default=4, help="warmup epochs")
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="gradient accumulation steps (disabled during warmup epochs)",
    )
    parser.add_argument(
        "--kill_protect",
        type=int,
        default=0,
        help="minimum epoch index to enable early-stop checking",
    )
    parser.add_argument("--num_workers", default=0, type=int, help="dataloader workers")
    parser.add_argument(
        "--port",
        type=int,
        default=12345,
        help="DDP init tcp port (overridden by torchrun env)",
    )
    parser.add_argument(
        "--log_name",
        type=str,
        default="",
        help="custom log folder name (defaults to timestamp)",
    )
    parser.add_argument(
        "--scilence",
        action="store_true",
        help="disable tqdm progress bars while keeping epoch/final summaries",
    )
    parser.add_argument("--local_rank", "--local-rank", default=-1, type=int)
    args = parser.parse_args()
    args.kill_protect = max(args.kill_protect, args.warmup)
    with open(args.model_arch_path) as fin:
        model_arch = json.load(fin)
    sp_token = DEFAULT_SP | get_rxn_special_tokens(args.num_class)

    if args.checkpoint != "":
        assert args.token_ckpt != "", "require token_ckpt when checkpoint is given"
        with open(args.token_ckpt, "rb") as fin:
            tokenizer = pickle.load(fin)
        tokenizer = ensure_tokenizer_special_tokens(tokenizer, sp_token)
    else:
        assert args.token_path != "", "file containing all tokens are required"
        tokenizer = load_tokenizer_from_json(
            args.token_path,
            sp_token=sp_token,
            require_token_to_atom=True,
        )

    model_arch = dict(model_arch)
    model_arch["n_words"] = tokenizer.get_token_size()
    model_arch["n_class"] = None
    model_arch["match_as_aux_loss"] = args.match_as_aux_loss

    fix_seed(args.seed)
    main_worker(args, tokenizer, model_arch)
