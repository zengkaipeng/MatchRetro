import argparse
import json
import pickle
from contextlib import nullcontext

import torch
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader

from model.matchretro import MatchRetro
from utils.ema import create_ema_wrapper
from utils.Dataset import RetroDataset2DMatchRetro, col_fn_retro_matchretro
from utils.data_utils import (
    load_rxn_class_labels,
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
    resolve_training_device,
    save_model_weights,
    set_training_seed,
)
from .loops import eval_matchretro_stage2, train_matchretro_stage2

if __name__ == "__main__":
    parser = argparse.ArgumentParser("MatchRetro Stage-II Training")
    add_stage2_arguments(
        parser,
        model_name="MatchRetro",
        base_log="log_matchretro",
        distributed=False,
        matchretro=True,
    )
    args = parser.parse_args()
    args.kill_protect = max(args.kill_protect, args.warmup)

    tokenizer, model_arch = prepare_stage2_runtime(
        args, parser, require_token_to_atom=True
    )
    print(args)
    use_rxn_class = model_arch.get("n_class", None) is not None
    train_df = read_reaction_split(args.data_path, "train")
    val_df = read_reaction_split(args.data_path, "val")
    test_df = read_reaction_split(args.data_path, "test")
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

    train_loader = DataLoader(
        train_set,
        collate_fn=col_fn_retro_matchretro,
        batch_size=args.bs,
        shuffle=True,
        num_workers=args.num_worker,
    )
    val_loader = DataLoader(
        val_set,
        collate_fn=col_fn_retro_matchretro,
        batch_size=args.eval_bs if args.use_greedy_eval else args.bs,
        shuffle=False,
        num_workers=args.num_worker,
    )
    test_loader = DataLoader(
        test_set,
        collate_fn=col_fn_retro_matchretro,
        batch_size=args.eval_bs if args.use_greedy_eval else args.bs,
        shuffle=False,
        num_workers=args.num_worker,
    )

    device = resolve_training_device(args.device)
    set_training_seed(args.seed)
    model = MatchRetro(**model_arch).to(device)
    load_initial_training_checkpoint(model, args, device)

    ema_config = load_ema_configuration(args)
    ema_wrapper = (
        create_ema_wrapper(model, ema_config) if ema_config is not None else None
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    lr_scher = ExponentialLR(optimizer, args.lrgamma)

    evaluation_policy = create_model_stage2_evaluation_policy(
        "matchretro",
        use_greedy=args.use_greedy_eval,
        distributed=False,
    )
    metric_best_val, metric_best_ep = (
        evaluation_policy.new_metric_tracking()
    )
    best_selection, best_ep = None, None

    log_dir, model_dir, token_dir = create_training_artifact_paths(
        args, model_arch.get("model", None)
    )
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

    with open(log_dir, "w") as fout:
        json.dump(log_info, fout, indent=4)
    with open(token_dir, "wb") as fout:
        pickle.dump(tokenizer, fout)

    for ep in range(args.epoch):
        print(f"[INFO] training at epoch {ep + 1}")
        loss = train_matchretro_stage2(
            loader=train_loader,
            model=model,
            optimizer=optimizer,
            tokenizer=tokenizer,
            device=device,
            pad="<PAD>",
            unk="<UNK>",
            cls_weight=args.cls_weight,
            match_weight=args.match_weight,
            warmup=(ep < args.warmup),
            grad_accum_steps=args.grad_accum_steps,
            ema_wrapper=ema_wrapper,
        )
        log_info["train_loss"].append(loss)

        ema_ctx = (
            ema_wrapper.apply_ema_weights()
            if ema_wrapper is not None else nullcontext()
        )
        with ema_ctx:
            if args.use_greedy_eval:
                valid_metric = eval_greedy_canonical(
                    loader=val_loader,
                    model=model,
                    model_type="matchretro",
                    device=device,
                    tokenizer=tokenizer,
                    max_len=args.max_len,
                ).get_all_value_dict()
                test_metric = None
            else:
                valid_metric = eval_matchretro_stage2(
                    loader=val_loader,
                    model=model,
                    tokenizer=tokenizer,
                    pad="<PAD>",
                    end="<END>",
                    device=device,
                    unk="<UNK>",
                )
                test_metric = eval_matchretro_stage2(
                    loader=test_loader,
                    model=model,
                    tokenizer=tokenizer,
                    pad="<PAD>",
                    end="<END>",
                    device=device,
                    unk="<UNK>",
                )
            log_info["valid_metric"].append(valid_metric)
            if test_metric is not None:
                log_info["test_metric"].append(test_metric)

            print("[TRAIN]", log_info["train_loss"][-1])
            print("[VALID]", log_info["valid_metric"][-1])
            if test_metric is not None:
                print("[TEST]", log_info["test_metric"][-1])

            if ep >= args.warmup:
                lr_scher.step()
                print("[Lr]", lr_scher.get_last_lr())

            with open(log_dir, "w") as fout:
                json.dump(log_info, fout, indent=4)

            evaluation_policy.update_metric_tracking(
                metric_best_val, metric_best_ep, valid_metric, ep
            )
            selection = evaluation_policy.selection_key(valid_metric)
            if best_selection is None or selection > best_selection:
                best_selection, best_ep = selection, ep
                save_model_weights(model, model_dir)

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

    print("[BEST EP]", best_ep)
    if args.use_greedy_eval:
        load_model_weights(model, model_dir, device)
        best_test_metric = eval_greedy_canonical(
            loader=test_loader,
            model=model,
            model_type="matchretro",
            device=device,
            tokenizer=tokenizer,
            max_len=args.max_len,
        ).get_all_value_dict()
        log_info["best_epoch"] = best_ep
        log_info["best_test_metric"] = best_test_metric
        with open(log_dir, "w") as fout:
            json.dump(log_info, fout, indent=4)
        print("[BEST TEST]", best_test_metric)
    else:
        print("[BEST TEST]", log_info["test_metric"][best_ep])
