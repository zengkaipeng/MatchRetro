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

from model.canonical_align import CanonicalAlign
from model.memory_align_no_matcher import MemoryAlignNoMatcher
from utils.Dataset import (
    SimpleSeqEvalDataset,
    TransDataset,
    col_fn_pretrain,
)
from utils.ablation_datasets import CanonicalSeqDataset
from utils.data_utils import (
    ensure_tokenizer_special_tokens,
    fix_seed,
    get_rxn_special_tokens,
    load_moles,
    load_tokenizer_from_json,
    should_early_stop_by_best_epoch,
)
from utils.distributed_utils import (
    cleanup_distributed,
    init_distributed_from_env,
    resolve_shared_run_name,
)
from utils.tokenlizer import DEFAULT_SP
from utils.training.canonical_align_training_ddp import (
    eval_canonical_align_stage1_ddp,
    train_canonical_align_stage1_ddp,
)


MODEL_VARIANTS = {
    "canonical": CanonicalAlign,
    "memory": MemoryAlignNoMatcher,
}


def create_log_model(args, model_type=None, run_name=None):
    run_name = (
        run_name
        if run_name is not None
        else (args.log_name if args.log_name != "" else str(time.time()))
    )
    if model_type is not None:
        folder = os.path.join(args.base_log, model_type, run_name)
    else:
        folder = os.path.join(args.base_log, run_name)
    os.makedirs(folder, exist_ok=True)
    return (
        os.path.join(folder, "log.json"),
        os.path.join(folder, "model.pth"),
        os.path.join(folder, "token.pkl"),
    )


def main_worker(args, tokenizer, model_arch):
    device, verbose = init_distributed_from_env(args)
    worker_idx = args.local_rank
    show_progress = verbose and not args.scilence
    print(
        f"[INFO][local_rank={args.local_rank}, global_rank={args.rank}] "
        f"Starting {args.model_variant} symbol/LG Stage-I worker"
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
        train_moles, train_reactants = load_moles(
            args.train_data_path,
            part=None,
            verbose=show_progress,
        )
        with open(args.valid_data_path) as fin:
            valid_smiles = json.load(fin)

        if args.model_variant == "canonical":
            train_set = CanonicalSeqDataset(
                train_moles + train_reactants
            )
            valid_set = CanonicalSeqDataset(valid_smiles)
        else:
            train_set = TransDataset(train_moles, train_reactants)
            valid_set = SimpleSeqEvalDataset(valid_smiles)

        train_sampler = DistributedSampler(train_set, shuffle=True)
        valid_sampler = DistributedSampler(valid_set, shuffle=False)
        train_loader = DataLoader(
            train_set,
            collate_fn=col_fn_pretrain,
            batch_size=args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=train_sampler,
            num_workers=args.num_workers,
        )
        valid_loader = DataLoader(
            valid_set,
            collate_fn=col_fn_pretrain,
            batch_size=args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=valid_sampler,
            num_workers=args.num_workers,
        )

        model_cls = MODEL_VARIANTS[args.model_variant]
        model = model_cls(**model_arch).to(device)
        model.lg_rep.requires_grad_(False)
        model.cls_layer.requires_grad_(False)
        if args.checkpoint != "":
            weight = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(weight, strict=True)

        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[worker_idx],
            output_device=worker_idx,
        )
        optimizer = torch.optim.Adam(
            (parameter for parameter in model.parameters()
             if parameter.requires_grad),
            lr=args.lr,
        )
        lr_scheduler = ExponentialLR(optimizer, args.lrgamma)
        best_metric, best_ep = None, None
        metric_best_value = {"trans_acc": -1.0, "token_acc": -1.0}
        metric_best_ep = {key: -1 for key in metric_best_value}
        log_info = {
            "args": args.__dict__,
            "model_arch": model_arch,
            "ablation_model": args.model_variant,
            "train_loss": [],
            "valid_metric": [],
        }

        if verbose:
            with open(log_dir, "w") as fout:
                json.dump(log_info, fout, indent=4)
            with open(token_dir, "wb") as fout:
                pickle.dump(tokenizer, fout)

        for epoch in range(args.epoch):
            if verbose:
                print(f"[INFO] training at epoch {epoch + 1}")
            train_sampler.set_epoch(epoch)
            loss = train_canonical_align_stage1_ddp(
                loader=train_loader,
                model=model,
                optimizer=optimizer,
                tokenizer=tokenizer,
                device=device,
                pad_token="<PAD>",
                unk_token="<UNK>",
                warmup=epoch < args.warmup,
                verbose=show_progress,
                grad_accum_steps=args.grad_accum_steps,
            )
            valid_results = eval_canonical_align_stage1_ddp(
                loader=valid_loader,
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
            valid_results.all_reduct(device)
            train_metric = loss.get_all_value_dict()
            valid_metric = valid_results.get_all_value_dict()
            log_info["train_loss"].append(train_metric)
            log_info["valid_metric"].append(valid_metric)

            for key, value in valid_metric.items():
                if value > metric_best_value[key]:
                    metric_best_value[key] = value
                    metric_best_ep[key] = epoch

            if verbose:
                print("[TRAIN]", train_metric)
                print("[VALID]", valid_metric)
                with open(log_dir, "w") as fout:
                    json.dump(log_info, fout, indent=4)
                current_metric = (
                    valid_metric["trans_acc"],
                    valid_metric["token_acc"],
                )
                if best_metric is None or current_metric > best_metric:
                    best_metric, best_ep = current_metric, epoch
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
            print("[BEST VALID]", log_info["valid_metric"][best_ep])
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Symbol/LG ablation Stage-I DDP")
    parser.add_argument(
        "--model_variant",
        required=True,
        choices=tuple(MODEL_VARIANTS),
    )
    parser.add_argument("--train_data_path", required=True, type=str)
    parser.add_argument("--valid_data_path", required=True, type=str)
    parser.add_argument("--model_arch_path", required=True, type=str)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--bs", type=int, default=512)
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--early_stop", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base_log", type=str, default="log_ablation")
    parser.add_argument("--token_path", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--token_ckpt", type=str, default="")
    parser.add_argument("--num_class", type=int, default=-1)
    parser.add_argument("--lrgamma", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--kill_protect", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--port", type=int, default=12345)
    parser.add_argument("--log_name", type=str, default="")
    parser.add_argument("--scilence", action="store_true")
    parser.add_argument("--local_rank", "--local-rank", default=-1, type=int)
    args = parser.parse_args()
    args.kill_protect = max(args.kill_protect, args.warmup)

    with open(args.model_arch_path) as fin:
        model_arch = json.load(fin)
    special_tokens = DEFAULT_SP | get_rxn_special_tokens(args.num_class)
    if args.checkpoint != "":
        if args.token_ckpt == "":
            raise ValueError("--checkpoint requires --token_ckpt")
        with open(args.token_ckpt, "rb") as fin:
            tokenizer = pickle.load(fin)
        tokenizer = ensure_tokenizer_special_tokens(
            tokenizer,
            special_tokens,
        )
    else:
        if args.token_path == "":
            raise ValueError("--token_path is required without a checkpoint")
        tokenizer = load_tokenizer_from_json(
            args.token_path,
            sp_token=special_tokens,
            require_token_to_atom=True,
        )

    model_arch = dict(model_arch)
    model_arch["n_words"] = tokenizer.get_token_size()
    model_arch["n_class"] = None
    fix_seed(args.seed)
    main_worker(args, tokenizer, model_arch)
