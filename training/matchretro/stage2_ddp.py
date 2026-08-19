import argparse
import json
import pickle
from contextlib import nullcontext

import torch
import torch.distributed as torch_dist
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from model.matchretro import MatchRetro
from utils.ema import create_ema_wrapper
from utils.Dataset import RetroDataset2DMatchRetro, col_fn_retro_matchretro
from utils.data_utils import (
    load_rxn_class_labels,
)
from utils.distributed_utils import (
    cleanup_distributed,
    DistributedEvalSampler,
    init_distributed_from_env,
    resolve_shared_run_name,
)
from training.common import (
    add_stage2_arguments,
    create_training_artifact_paths,
    create_model_stage2_evaluation_policy,
    eval_greedy_canonical,
    load_ema_configuration,
    load_initial_training_checkpoint,
    load_model_weights,
    prepare_stage2_runtime,
    read_reaction_split,
    save_model_weights,
    set_training_seed,
)
from .loops_ddp import eval_matchretro_stage2_ddp, train_matchretro_stage2_ddp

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
        log_dir, model_dir, token_dir = create_training_artifact_paths(
            args, model_arch.get("model", None), run_name
        )

        train_df = read_reaction_split(args.data_path, "train")
        val_df = read_reaction_split(args.data_path, "val")
        test_df = read_reaction_split(args.data_path, "test")

        use_rxn_class = model_arch.get("n_class", None) is not None
        num_class = model_arch.get("n_class", None)

        train_set = RetroDataset2DMatchRetro(
            rxns=train_df["reactants>reagents>production"].tolist(),
            rxn_class=load_rxn_class_labels(
                train_df, context="train split", num_class=num_class
            ) if use_rxn_class else None,
            aug_prob=args.smiles_aug_prob,
        )
        val_set = RetroDataset2DMatchRetro(
            rxns=val_df["reactants>reagents>production"].tolist(),
            rxn_class=load_rxn_class_labels(
                val_df, context="val split", num_class=num_class
            ) if use_rxn_class else None,
            aug_prob=0,
        )
        test_set = RetroDataset2DMatchRetro(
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
            collate_fn=col_fn_retro_matchretro,
            batch_size=args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=train_sampler,
            num_workers=args.num_workers,
        )
        valid_loader = DataLoader(
            val_set,
            collate_fn=col_fn_retro_matchretro,
            batch_size=args.eval_bs if args.use_greedy_eval else args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=val_sampler,
            num_workers=args.num_workers,
        )
        test_loader = DataLoader(
            test_set,
            collate_fn=col_fn_retro_matchretro,
            batch_size=args.eval_bs if args.use_greedy_eval else args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=test_sampler,
            num_workers=args.num_workers,
        )

        model = MatchRetro(**model_arch).to(device)
        load_initial_training_checkpoint(model, args, device)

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

        evaluation_policy = create_model_stage2_evaluation_policy(
            "matchretro",
            use_greedy=args.use_greedy_eval,
            distributed=True,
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

            loss = train_matchretro_stage2_ddp(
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
                    valid_results = eval_matchretro_stage2_ddp(
                        loader=valid_loader,
                        model=model,
                        device=device,
                        tokenizer=tokenizer,
                        pad_token="<PAD>",
                        end_token="<END>",
                        unk_token="<UNK>",
                        verbose=show_progress,
                    )
                    test_results = eval_matchretro_stage2_ddp(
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
    add_stage2_arguments(
        parser,
        model_name="MatchRetro",
        base_log="log_matchretro",
        distributed=True,
        matchretro=True,
    )
    args = parser.parse_args()
    args.kill_protect = max(args.kill_protect, args.warmup)
    tokenizer, model_arch = prepare_stage2_runtime(
        args, parser, require_token_to_atom=True
    )
    ema_config = load_ema_configuration(args)
    set_training_seed(args.seed)
    main_worker(args, tokenizer, model_arch, ema_config)
