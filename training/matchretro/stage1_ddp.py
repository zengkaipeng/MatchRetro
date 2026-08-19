import argparse
import json
import pickle

import torch
import torch.distributed as torch_dist
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from model.matchretro import MatchRetro
from utils.Dataset import (
    SimpleSeqEvalDataset,
    TransDataset,
    col_fn_pretrain_matchretro,
)
from utils.data_utils import (
    load_moles,
    should_early_stop_by_best_epoch,
)
from utils.distributed_utils import (
    cleanup_distributed,
    init_distributed_from_env,
    resolve_shared_run_name,
)
from training.common import (
    add_stage1_arguments,
    create_training_artifact_paths,
    load_initial_training_checkpoint,
    prepare_stage1_runtime,
    set_training_seed,
)
from .loops_ddp import eval_matchretro_ae_ddp, train_matchretro_ae_ddp


def main_worker(args, tokenizer, model_arch):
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

        train_moles, train_reac = load_moles(
            args.train_data_path, part=None, verbose=show_progress
        )
        with open(args.valid_data_path) as fin:
            valid_smiles = json.load(fin)

        train_set = TransDataset(train_moles, train_reac)
        test_set = SimpleSeqEvalDataset(valid_smiles)

        train_sampler = DistributedSampler(train_set, shuffle=True)
        test_sampler = DistributedSampler(test_set, shuffle=False)

        train_loader = DataLoader(
            train_set,
            collate_fn=col_fn_pretrain_matchretro,
            batch_size=args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=train_sampler,
            num_workers=args.num_workers,
        )
        test_loader = DataLoader(
            test_set,
            collate_fn=col_fn_pretrain_matchretro,
            batch_size=args.bs,
            shuffle=False,
            pin_memory=True,
            sampler=test_sampler,
            num_workers=args.num_workers,
        )

        model = MatchRetro(**model_arch).to(device)
        model.cls_layer.requires_grad_(False)
        model.lg_rep.requires_grad_(False)
        load_initial_training_checkpoint(model, args, device)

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
            loss = train_matchretro_ae_ddp(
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
            test_results = eval_matchretro_ae_ddp(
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
    parser = argparse.ArgumentParser("MatchRetro Stage-I Training DDP")
    add_stage1_arguments(
        parser,
        model_name="MatchRetro",
        base_log="log_matchretro_ae",
        distributed=True,
        matchretro=True,
    )
    args = parser.parse_args()
    args.kill_protect = max(args.kill_protect, args.warmup)
    tokenizer, model_arch = prepare_stage1_runtime(
        args, require_token_to_atom=True
    )
    set_training_seed(args.seed)
    main_worker(args, tokenizer, model_arch)
