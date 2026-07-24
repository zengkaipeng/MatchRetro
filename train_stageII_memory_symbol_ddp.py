import argparse
import json
import os
import pickle
import time
from contextlib import nullcontext

import pandas
import torch
import torch.distributed as torch_dist
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from model.memory_align_no_matcher import (
    MemoryAlignNoMatcher,
    TOKEN_TYPE_MODE_SYMBOL_LG,
    TOKEN_TYPE_MODE_SYMBOL_ONLY,
)
from utils.Dataset import RetroDataset2DExpAlign
from utils.ablation_datasets import col_fn_retro_memory_symbol
from utils.data_utils import (
    ensure_tokenizer_special_tokens,
    fix_seed,
    get_rxn_special_tokens,
    load_rxn_class_labels,
    should_early_stop_by_best_epoch,
)
from utils.distributed_utils import (
    cleanup_distributed,
    init_distributed_from_env,
    resolve_shared_run_name,
)
from utils.ema import create_ema_wrapper
from utils.tokenlizer import DEFAULT_SP
from utils.training.canonical_align_training_ddp import (
    eval_canonical_align_stage1_ddp,
    train_canonical_align_stage1_ddp,
)


CHECKPOINT_MODE_STAGE1 = "stage1_symbol_lg"
CHECKPOINT_MODE_SYMBOL_ONLY = "symbol_only"
CHECKPOINT_MODE_CHOICES = (
    CHECKPOINT_MODE_STAGE1,
    CHECKPOINT_MODE_SYMBOL_ONLY,
)


def create_log_model(args, model_type=None, run_name=None):
    run_name = (
        run_name
        if run_name is not None
        else (args.log_name if args.log_name != "" else str(time.time()))
    )
    folder = (
        os.path.join(args.base_log, model_type, run_name)
        if model_type is not None
        else os.path.join(args.base_log, run_name)
    )
    os.makedirs(folder, exist_ok=True)
    return (
        os.path.join(folder, "log.json"),
        os.path.join(folder, "model.pth"),
        os.path.join(folder, "token.pkl"),
    )


def read_split(data_path, split):
    return pandas.read_csv(
        os.path.join(data_path, f"canonicalized_raw_{split}.csv")
    )


def build_dataset(args, dataframe, split, model_arch):
    use_rxn_class = model_arch.get("n_class") is not None
    rxn_class = (
        load_rxn_class_labels(
            dataframe,
            context=f"{split} split",
            num_class=model_arch.get("n_class"),
        )
        if use_rxn_class else None
    )
    return RetroDataset2DExpAlign(
        rxns=dataframe["reactants>reagents>production"].tolist(),
        rxn_class=rxn_class,
        aug_prob=args.smiles_aug_prob if split == "train" else 0,
    )


def load_initial_weights(model, checkpoint, checkpoint_mode, device):
    weight = torch.load(checkpoint, map_location=device)
    load_result = model.load_state_dict(weight, strict=True)
    if checkpoint_mode == CHECKPOINT_MODE_STAGE1:
        model.set_token_type_mode(TOKEN_TYPE_MODE_SYMBOL_ONLY)
    return load_result


def main_worker(args, tokenizer, model_arch, ema_config):
    device, verbose = init_distributed_from_env(args)
    worker_idx = args.local_rank
    show_progress = verbose and not args.scilence
    print(
        f"[INFO][local_rank={args.local_rank}, global_rank={args.rank}] "
        "Starting memory-symbol Stage-II worker"
    )
    if verbose:
        print(args)

    try:
        run_name = resolve_shared_run_name(args.log_name)
        log_dir, model_dir, token_dir = create_log_model(
            args,
            model_arch.get("model"),
            run_name,
        )
        dataframes = {
            split: read_split(args.data_path, split)
            for split in ("train", "val", "test")
        }
        datasets = {
            split: build_dataset(args, dataframe, split, model_arch)
            for split, dataframe in dataframes.items()
        }
        samplers = {
            split: DistributedSampler(
                dataset,
                shuffle=split == "train",
            )
            for split, dataset in datasets.items()
        }
        loaders = {
            split: DataLoader(
                dataset,
                collate_fn=col_fn_retro_memory_symbol,
                batch_size=args.bs,
                shuffle=False,
                pin_memory=True,
                sampler=samplers[split],
                num_workers=args.num_workers,
            )
            for split, dataset in datasets.items()
        }

        initial_token_type_mode = (
            TOKEN_TYPE_MODE_SYMBOL_LG
            if args.checkpoint_mode == CHECKPOINT_MODE_STAGE1
            else TOKEN_TYPE_MODE_SYMBOL_ONLY
        )
        model = MemoryAlignNoMatcher(
            **model_arch,
            token_type_mode=initial_token_type_mode,
        ).to(device)
        load_initial_weights(
            model,
            args.checkpoint,
            args.checkpoint_mode,
            device,
        )
        ema_wrapper = (
            create_ema_wrapper(model, ema_config)
            if args.use_ema else None
        )
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[worker_idx],
            output_device=worker_idx,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        lr_scheduler = ExponentialLR(optimizer, args.lrgamma)
        best_primary, best_ep = None, None
        metric_best_value = {"trans_acc": -1.0, "token_acc": -1.0}
        metric_best_ep = {key: -1 for key in metric_best_value}
        log_info = {
            "args": args.__dict__,
            "model_arch": model_arch,
            "ablation_model": "memory_symbol",
            "token_type_mode": TOKEN_TYPE_MODE_SYMBOL_ONLY,
            "ema_config": ema_config,
            "train_loss": [],
            "valid_metric": [],
            "test_metric": [],
        }

        if verbose:
            with open(log_dir, "w") as fout:
                json.dump(log_info, fout, indent=4)
            with open(token_dir, "wb") as fout:
                pickle.dump(tokenizer, fout)

        for epoch in range(args.epoch):
            if verbose:
                print(f"[INFO] training at epoch {epoch + 1}")
            samplers["train"].set_epoch(epoch)
            loss = train_canonical_align_stage1_ddp(
                loader=loaders["train"],
                model=model,
                optimizer=optimizer,
                device=device,
                tokenizer=tokenizer,
                pad_token="<PAD>",
                unk_token="<UNK>",
                warmup=epoch < args.warmup,
                verbose=show_progress,
                grad_accum_steps=args.grad_accum_steps,
                ema_wrapper=ema_wrapper,
            )
            ema_context = (
                ema_wrapper.apply_ema_weights()
                if ema_wrapper is not None else nullcontext()
            )
            with ema_context:
                valid_results = eval_canonical_align_stage1_ddp(
                    loader=loaders["val"],
                    model=model,
                    device=device,
                    tokenizer=tokenizer,
                    verbose=show_progress,
                )
                test_results = eval_canonical_align_stage1_ddp(
                    loader=loaders["test"],
                    model=model,
                    device=device,
                    tokenizer=tokenizer,
                    verbose=show_progress,
                )
                torch_dist.barrier()
                loss.all_reduct(device)
                valid_results.all_reduct(device)
                test_results.all_reduct(device)

                train_metric = loss.get_all_value_dict()
                valid_metric = valid_results.get_all_value_dict()
                test_metric = test_results.get_all_value_dict()
                log_info["train_loss"].append(train_metric)
                log_info["valid_metric"].append(valid_metric)
                log_info["test_metric"].append(test_metric)
                for key, value in valid_metric.items():
                    if value > metric_best_value[key]:
                        metric_best_value[key] = value
                        metric_best_ep[key] = epoch

                if verbose:
                    print("[TRAIN]", train_metric)
                    print("[VALID]", valid_metric)
                    print("[TEST]", test_metric)
                    with open(log_dir, "w") as fout:
                        json.dump(log_info, fout, indent=4)
                    current_primary = (
                        valid_metric["trans_acc"],
                        valid_metric["token_acc"],
                    )
                    if best_primary is None or current_primary > best_primary:
                        best_primary, best_ep = current_primary, epoch
                        torch.save(model.module.state_dict(), model_dir)

            if epoch >= args.warmup:
                lr_scheduler.step()
                if verbose:
                    print("[INFO] last_lr:", lr_scheduler.get_last_lr())

            if (
                args.early_stop >= 5
                and epoch + 1 >= max(args.kill_protect, args.early_stop)
                and should_early_stop_by_best_epoch(
                    metric_best_ep,
                    epoch,
                    args.early_stop,
                )
            ):
                break

        if verbose:
            print("[BEST EP]", best_ep)
            print("[BEST TEST]", log_info["test_metric"][best_ep])
    finally:
        cleanup_distributed()


def build_parser():
    parser = argparse.ArgumentParser("Memory-symbol Stage-II DDP")
    parser.add_argument("--data_path", required=True, type=str)
    parser.add_argument("--model_arch_path", required=True, type=str)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--bs", type=int, default=512)
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--early_stop", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--smiles_aug_prob", type=float, default=1.0)
    parser.add_argument("--base_log", type=str, default="log_ablation")
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--token_ckpt", required=True, type=str)
    parser.add_argument(
        "--checkpoint_mode",
        choices=CHECKPOINT_MODE_CHOICES,
        default=CHECKPOINT_MODE_STAGE1,
    )
    parser.add_argument("--lrgamma", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--kill_protect", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--port", type=int, default=12345)
    parser.add_argument("--log_name", type=str, default="")
    parser.add_argument("--scilence", action="store_true")
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--ema_config", type=str, default="")
    parser.add_argument("--local_rank", "--local-rank", default=-1, type=int)
    return parser


def main():
    args = build_parser().parse_args()
    args.kill_protect = max(args.kill_protect, args.warmup)
    with open(args.model_arch_path) as fin:
        model_arch = json.load(fin)
    special_tokens = DEFAULT_SP | get_rxn_special_tokens(
        model_arch.get("n_class")
    )
    with open(args.token_ckpt, "rb") as fin:
        tokenizer = pickle.load(fin)
    tokenizer = ensure_tokenizer_special_tokens(tokenizer, special_tokens)
    model_arch = dict(model_arch)
    model_arch["n_words"] = tokenizer.get_token_size()

    if args.use_ema:
        if args.ema_config == "":
            raise ValueError("--use_ema requires --ema_config")
        with open(args.ema_config) as fin:
            ema_config = json.load(fin)
    else:
        ema_config = None

    fix_seed(args.seed)
    main_worker(args, tokenizer, model_arch, ema_config)


if __name__ == "__main__":
    main()
