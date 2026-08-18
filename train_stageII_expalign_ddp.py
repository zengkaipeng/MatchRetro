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

from model.matchretro import MatchRetro
from utils.ema import create_ema_wrapper
from utils.Dataset import RetroDataset2DExpAlign, col_fn_retro_expalign
from utils.data_utils import (
    ensure_tokenizer_special_tokens,
    fix_seed,
    get_rxn_special_tokens,
    load_rxn_class_labels,
    load_tokenizer_from_json,
)
from utils.distributed_utils import (
    cleanup_distributed,
    DistributedEvalSampler,
    init_distributed_from_env,
    resolve_shared_run_name,
)
from utils.tokenlizer import DEFAULT_SP
from utils.training import (
    add_greedy_eval_arguments,
    create_stage2_evaluation_policy,
    eval_expalign_stage2_ddp,
    eval_greedy_canonical,
    load_model_weights,
    resolve_greedy_eval_arguments,
    save_model_weights,
    train_expalign_stage2_ddp,
)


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


def _read_split(data_path, split):
    split_path = os.path.join(data_path, f"canonicalized_raw_{split}.csv")
    return pandas.read_csv(split_path)

def main_worker(args, tokenizer, model_arch, ema_config):
    device, verbose = init_distributed_from_env(args)
    print(
        f"[INFO][local_rank={args.local_rank}, gloval_rank={args.rank}] "
        "Starting torchrun worker"
    )
    show_progress = verbose and (not args.silence)
    worker_idx = args.local_rank
    if verbose:
        print(args)

    try:
        run_name = resolve_shared_run_name(args.log_name)
        log_dir, model_dir, token_dir = create_log_model(
            args, model_arch.get("model", None), run_name
        )

        train_df = _read_split(args.data_path, "train")
        val_df = _read_split(args.data_path, "val")
        test_df = _read_split(args.data_path, "test")

        use_rxn_class = model_arch.get("n_class", None) is not None
        num_class = model_arch.get("n_class", None)

        train_set = RetroDataset2DExpAlign(
            rxns=train_df["reactants>reagents>production"].tolist(),
            rxn_class=load_rxn_class_labels(
                train_df, context="train split", num_class=num_class
            ) if use_rxn_class else None,
            aug_prob=args.smiles_aug_prob,
        )
        val_set = RetroDataset2DExpAlign(
            rxns=val_df["reactants>reagents>production"].tolist(),
            rxn_class=load_rxn_class_labels(
                val_df, context="val split", num_class=num_class
            ) if use_rxn_class else None,
            aug_prob=0,
        )
        test_set = RetroDataset2DExpAlign(
            rxns=test_df["reactants>reagents>production"].tolist(),
            rxn_class=load_rxn_class_labels(
                test_df, context="test split", num_class=num_class
            ) if use_rxn_class else None,
            aug_prob=0,
        )

        train_sampler = DistributedSampler(train_set, shuffle=True)
        if args.use_greedy_eval:
            val_sampler = DistributedEvalSampler(val_set)
            test_sampler = DistributedEvalSampler(test_set)
        else:
            val_sampler = DistributedSampler(val_set, shuffle=False)
            test_sampler = DistributedSampler(test_set, shuffle=False)

        train_loader = DataLoader(
            train_set,
            collate_fn=col_fn_retro_expalign,
            batch_size=args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=train_sampler,
            num_workers=args.num_workers,
        )
        valid_loader = DataLoader(
            val_set,
            collate_fn=col_fn_retro_expalign,
            batch_size=args.eval_bs if args.use_greedy_eval else args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=val_sampler,
            num_workers=args.num_workers,
        )
        test_loader = DataLoader(
            test_set,
            collate_fn=col_fn_retro_expalign,
            batch_size=args.eval_bs if args.use_greedy_eval else args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=test_sampler,
            num_workers=args.num_workers,
        )

        model = MatchRetro(**model_arch).to(device)
        if args.checkpoint != "":
            weight = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(weight, strict=args.strict_load)

        if args.use_ema:
            ema_wrapper = create_ema_wrapper(model, ema_config)
        else:
            ema_wrapper = None

        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[worker_idx],
            output_device=worker_idx,
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        lr_scher = ExponentialLR(optimizer, args.lrgamma)

        evaluation_policy = create_stage2_evaluation_policy(
            use_greedy=args.use_greedy_eval,
            fast_primary_metric="overall_acc",
            fast_metric_names=(
                "token_acc", "cls_acc", "match_acc", "overall_acc"
            ),
        )
        metric_best_val, metric_best_ep = (
            evaluation_policy.new_metric_tracking()
        )
        best_selection, best_ep = None, None

        log_info = {
            "args": args.__dict__,
            "model_arch": model_arch,
            "ema_config": ema_config,
            "train_loss": [],
            "valid_metric": [],
            "test_metric": [],
        }
        if args.use_greedy_eval:
            log_info["evaluation_mode"] = "greedy_canonical"
            log_info["best_test_metric"] = None

        if verbose:
            with open(log_dir, "w") as fout:
                json.dump(log_info, fout, indent=4)
            with open(token_dir, "wb") as fout:
                pickle.dump(tokenizer, fout)

        for ep in range(args.epoch):
            if verbose:
                print(f"[INFO] training at epoch {ep + 1}")
            train_sampler.set_epoch(ep)

            loss = train_expalign_stage2_ddp(
                loader=train_loader,
                model=model,
                optimizer=optimizer,
                device=device,
                tokenizer=tokenizer,
                pad_token="<PAD>",
                unk="<UNK>",
                cls_weight=args.cls_weight,
                match_weight=args.match_weight,
                warmup=(ep < args.warmup),
                verbose=show_progress,
                grad_accum_steps=args.grad_accum_steps,
                ema_wrapper=ema_wrapper,
            )
            ema_ctx = (
                ema_wrapper.apply_ema_weights()
                if ema_wrapper is not None else nullcontext()
            )
            with ema_ctx:
                if args.use_greedy_eval:
                    valid_results = eval_greedy_canonical(
                        loader=valid_loader,
                        model=model.module,
                        model_type="matchretro",
                        device=device,
                        tokenizer=tokenizer,
                        max_len=args.max_len,
                        verbose=show_progress,
                    )
                    test_results = None
                else:
                    valid_results = eval_expalign_stage2_ddp(
                        loader=valid_loader,
                        model=model,
                        device=device,
                        tokenizer=tokenizer,
                        pad_token="<PAD>",
                        end_token="<END>",
                        unk_token="<UNK>",
                        verbose=show_progress,
                    )
                    test_results = eval_expalign_stage2_ddp(
                        loader=test_loader,
                        model=model,
                        device=device,
                        tokenizer=tokenizer,
                        pad_token="<PAD>",
                        end_token="<END>",
                        unk_token="<UNK>",
                        verbose=show_progress,
                    )

                torch_dist.barrier()
                loss.all_reduct(device)
                valid_results.all_reduct(device)
                if test_results is not None:
                    test_results.all_reduct(device)

                log_info["train_loss"].append(loss.get_all_value_dict())
                log_info["valid_metric"].append(valid_results.get_all_value_dict())
                if test_results is not None:
                    log_info["test_metric"].append(
                        test_results.get_all_value_dict()
                    )

                if ep >= args.warmup:
                    lr_scher.step()
                    if verbose:
                        print("[INFO] last_lr:", lr_scher.get_last_lr())

                valid_metric = log_info["valid_metric"][-1]
                selection = evaluation_policy.selection_key(valid_metric)
                is_best = best_selection is None or selection > best_selection
                if is_best:
                    best_selection, best_ep = selection, ep

                if verbose:
                    print("[TRAIN]", log_info["train_loss"][-1])
                    print("[VALID]", log_info["valid_metric"][-1])
                    if test_results is not None:
                        print("[TEST]", log_info["test_metric"][-1])
                    with open(log_dir, "w") as fout:
                        json.dump(log_info, fout, indent=4)
                    if is_best:
                        save_model_weights(model, model_dir)

                evaluation_policy.update_metric_tracking(
                    metric_best_val, metric_best_ep, valid_metric, ep
                )

            if (
                args.early_stop >= 5
                and ep + 1 >= max(args.kill_protect, args.early_stop)
            ):
                if evaluation_policy.should_early_stop(
                    metric_best_ep, ep, args.early_stop
                ):
                    break

        if best_ep is None:
            raise RuntimeError("Training completed without a selected checkpoint")

        torch_dist.barrier()
        if args.use_greedy_eval:
            load_model_weights(model, model_dir, device)
            best_test_results = eval_greedy_canonical(
                loader=test_loader,
                model=model.module,
                model_type="matchretro",
                device=device,
                tokenizer=tokenizer,
                max_len=args.max_len,
                verbose=show_progress,
            )
            best_test_results.all_reduct(device)
            best_test_metric = best_test_results.get_all_value_dict()
            if verbose:
                log_info["best_epoch"] = best_ep
                log_info["best_test_metric"] = best_test_metric
                with open(log_dir, "w") as fout:
                    json.dump(log_info, fout, indent=4)
                print("[BEST EP]", best_ep)
                print("[BEST TEST]", best_test_metric)
        elif verbose:
            print("[BEST EP]", best_ep)
            print("[BEST TEST]", log_info["test_metric"][best_ep])
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("MatchRetro Stage-II Training DDP")
    parser.add_argument(
        "--data_path",
        required=True,
        type=str,
        help="directory containing canonicalized_raw_{train,val,test}.csv",
    )
    parser.add_argument(
        "--model_arch_path",
        required=True,
        type=str,
        help="json path containing MatchRetro architecture config",
    )
    parser.add_argument("--seed", type=int, default=2025, help="random seed")
    parser.add_argument("--bs", type=int, default=512, help="batch size per process")
    parser.add_argument("--epoch", type=int, default=200, help="max epoch")
    parser.add_argument(
        "--early_stop",
        default=10,
        type=int,
        help="early-stop window (effective when >=5)",
    )
    parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")
    parser.add_argument(
        "--smiles_aug_prob",
        type=float,
        default=1.0,
        help="smiles randomization probability for train split",
    )
    parser.add_argument(
        "--cls_weight",
        type=float,
        default=1.0,
        help="weight for cls loss",
    )
    parser.add_argument(
        "--match_weight",
        type=float,
        default=1.0,
        help="weight for match loss",
    )
    parser.add_argument(
        "--base_log",
        default="log_matchretro",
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
        "--strict_load",
        action="store_true",
        help="load checkpoint with strict=True (default: strict=False)",
    )
    parser.add_argument(
        "--token_ckpt",
        type=str,
        default="",
        help="tokenizer checkpoint path (required with --checkpoint)",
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
    parser.add_argument("--num_workers", type=int, default=0, help="dataloader workers")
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
        "--silence",
        action="store_true",
        help="disable tqdm progress bars while keeping epoch/final summaries",
    )
    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="evaluate/save with EMA weights during Stage-II training",
    )
    parser.add_argument(
        "--ema_config",
        type=str,
        default="",
        help="json file containing EMA config",
    )
    add_greedy_eval_arguments(parser)
    parser.add_argument("--local_rank", "--local-rank", default=-1, type=int)
    args = parser.parse_args()
    args.kill_protect = max(args.kill_protect, args.warmup)
    with open(args.model_arch_path) as fin:
        model_arch = json.load(fin)
    resolve_greedy_eval_arguments(parser, args, model_arch)
    use_rxn_class = model_arch.get("n_class", None) is not None
    sp_token = DEFAULT_SP | get_rxn_special_tokens(model_arch.get("n_class", None))

    if args.checkpoint != "":
        assert args.token_ckpt != "", "require token_ckpt when checkpoint is given"
        with open(args.token_ckpt, "rb") as fin:
            tokenizer = pickle.load(fin)
        tokenizer = ensure_tokenizer_special_tokens(tokenizer, sp_token)
    else:
        assert args.token_path != "", "file containing all tokens are required"
        tokenizer = load_tokenizer_from_json(
            args.token_path,
            sp_token,
            require_token_to_atom=True,
        )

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
