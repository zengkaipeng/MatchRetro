import pickle
import torch
import argparse
import json

from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ExponentialLR

from model.ualign import UAlign
from utils.training import train_g2s, eval_g2s
from utils.data_utils import (
    load_moles,
    should_early_stop_by_best_epoch,
)
from utils.Dataset import TransDataset, SimpleSeqEvalDataset, col_fn_pretrain
from utils.training import (
    add_stage1_arguments,
    create_training_artifact_paths,
    load_initial_training_checkpoint,
    prepare_stage1_runtime,
    resolve_training_device,
    set_training_seed,
)


if __name__ == '__main__':
    parser = argparse.ArgumentParser("UAlign Stage-I Training")
    add_stage1_arguments(
        parser,
        model_name="UAlign",
        base_log="log_ualign_ae",
        distributed=False,
        matchretro=False,
    )

    args = parser.parse_args()
    args.kill_protect = max(args.kill_protect, args.warmup)
    print(args)
    tokenizer, model_arch = prepare_stage1_runtime(
        args, require_token_to_atom=False
    )
    log_dir, model_dir, token_dir = create_training_artifact_paths(
        args, model_arch.get("model", None), model_filename="mod.pth"
    )
    device = resolve_training_device(args.device)

    set_training_seed(args.seed)

    train_moles, train_reacts = load_moles(
        args.train_data_path, part=None, verbose=True
    )
    train_set = TransDataset(train_moles, train_reacts)

    with open(args.valid_data_path) as Fin:
        test_set = SimpleSeqEvalDataset(json.load(Fin))

    train_loader = DataLoader(
        train_set, collate_fn=col_fn_pretrain, batch_size=args.bs,
        shuffle=True, num_workers=args.num_worker
    )
    test_loader = DataLoader(
        test_set, collate_fn=col_fn_pretrain, batch_size=args.bs,
        shuffle=False, num_workers=args.num_worker
    )

    model = UAlign(**model_arch).to(device)

    load_initial_training_checkpoint(model, args, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    lr_scher = ExponentialLR(optimizer, args.lrgamma)
    best_metric, best_ep = None, None
    metric_best_val = {"seq_acc": -1.0, "token_acc": -1.0}
    metric_best_ep = {k: -1 for k in metric_best_val.keys()}

    log_info = {
        'args': args.__dict__,
        'model_arch': model_arch,
        'train_loss': [],
        'test_metric': []
    }

    with open(log_dir, 'w') as Fout:
        json.dump(log_info, Fout, indent=4)

    with open(token_dir, 'wb') as Fout:
        pickle.dump(tokenizer, Fout)

    for ep in range(args.epoch):
        print(f'[INFO] traing at epoch {ep + 1}')

        loss = train_g2s(
            loader=train_loader, model=model, optimizer=optimizer,
            tokenizer=tokenizer, device=device, pad='<PAD>', unk="<UNK>",
            warmup=(ep < args.warmup),
            grad_accum_steps=args.grad_accum_steps,
        )
        log_info['train_loss'].append(loss)

        test_metric = eval_g2s(
            loader=test_loader, model=model, tokenizer=tokenizer,
            pad='<PAD>', end='<END>', device=device, unk="<UNK>"
        )

        log_info['test_metric'].append(test_metric)

        print('[TRAIN]', log_info['train_loss'][-1])
        print('[TEST]', log_info['test_metric'][-1])

        if ep >= args.warmup:
            lr_scher.step()
            print('[Lr]', lr_scher.get_last_lr())

        with open(log_dir, 'w') as Fout:
            json.dump(log_info, Fout, indent=4)

        seq_acc = test_metric["seq_acc"]
        tok_acc = test_metric["token_acc"]
        this_metric = (seq_acc, tok_acc)
        if best_metric is None or this_metric > best_metric:
            best_metric, best_ep = this_metric, ep
            torch.save(model.state_dict(), model_dir)

        for k, v in test_metric.items():
            if v > metric_best_val[k]:
                metric_best_val[k] = v
                metric_best_ep[k] = ep

        if (
            args.early_stop >= 5
            and ep + 1 >= max(args.kill_protect, args.early_stop)
        ):
            if should_early_stop_by_best_epoch(
                metric_best_ep, ep, args.early_stop
            ):
                break

    print('[BEST RECON EP]', best_ep)
    print('[BEST RECON]', log_info['test_metric'][best_ep])
