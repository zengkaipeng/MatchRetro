import pickle
import torch
import argparse
import json
import os
import time

from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ExponentialLR

from model.ualign import UAlign
from utils.training import train_g2s, eval_g2s
from utils.data_utils import (
    fix_seed, check_early_stop, load_moles, load_tokenizer_from_json
)
from utils.Dataset import TransDataset, SimpleSeqEvalDataset, col_fn_pretrain


def create_log_model(args, model_type=None):
    """
    Returns log/model/token directories & creates the log folder if necessary.
    Uses args.log_name if provided, otherwise uses a timestamp.
    """
    ts_x = args.log_name if args.log_name != '' else str(time.time())
    if model_type is not None:
        detail_log_folder = os.path.join(args.base_log, model_type, ts_x)
    else:
        detail_log_folder = os.path.join(args.base_log, ts_x)
    if not os.path.exists(detail_log_folder):
        os.makedirs(detail_log_folder)

    detail_log_dir = os.path.join(detail_log_folder, f'log.json')
    detail_model_dir = os.path.join(detail_log_folder, f'mod.pth')
    token_path = os.path.join(detail_log_folder, f'token.pkl')
    return detail_log_dir, detail_model_dir, token_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Graph Edit Exp, Sparse Model')
    # data / training settings
    parser.add_argument(
        '--train_data_path', required=True, type=str,
        help='single csv file path containing training reactions'
    )
    parser.add_argument(
        '--valid_data_path', required=True, type=str,
        help='the path of json files containing moles for validation'
    )
    parser.add_argument(
        '--seed', type=int, default=2023,
        help='the seed for training'
    )
    parser.add_argument(
        '--bs', type=int, default=512,
        help='the batch size for training'
    )
    parser.add_argument(
        '--epoch', type=int, default=200,
        help='the max epoch for training'
    )
    parser.add_argument(
        '--early_stop', default=10, type=int,
        help='number of epochs to judger early stop '
        ', will be ignored when it\'s less than 5'
    )
    parser.add_argument(
        '--device', default=-1, type=int,
        help='the device for running exps'
    )
    parser.add_argument(
        '--lr', default='1e-3', type=float,
        help='the learning rate for training'
    )

    parser.add_argument(
        '--base_log', default='log_ualign_ae', type=str,
        help='the base dir of logging'
    )
    parser.add_argument(
        '--model_arch_path', required=True, type=str,
        help='json path for UAlign architecture args'
    )
    parser.add_argument(
        '--token_path', type=str, default='',
        help='the path of json containing tokens'
    )
    parser.add_argument(
        '--checkpoint', type=str, default='',
        help='the checkpoint for pretrained model'
    )
    parser.add_argument(
        '--token_ckpt', type=str, default='',
        help='the path of token checkpoint, required while' +
        ' checkpoint is specified'
    )
    parser.add_argument(
        '--lrgamma', type=float, default=1,
        help='the gamma for lr_scheduler weight decay'
    )
    parser.add_argument(
        '--warmup', type=int, default=4,
        help='the epochs of warmup epochs'
    )
    parser.add_argument(
        '--kill_protect', type=int, default=0,
        help='minimum epoch index to enable early-stop checking'
    )
    parser.add_argument(
        '--num_worker', type=int, default=0,
        help='the number of worker for dataloader'
    )
    parser.add_argument(
        '--log_name', type=str, default='',
        help='the name of log file, if not given, will use the timestamp'
    )

    args = parser.parse_args()
    args.kill_protect = max(args.kill_protect, args.warmup)
    print(args)
    with open(args.model_arch_path) as Fin:
        model_arch = json.load(Fin)

    if args.checkpoint != '':
        assert args.token_ckpt != '', \
            'require token_ckpt when checkpoint is given'
        with open(args.token_ckpt, 'rb') as Fin:
            tokenizer = pickle.load(Fin)
    else:
        assert args.token_path != '', 'file containing all tokens are required'
        tokenizer = load_tokenizer_from_json(args.token_path)

    # Ensure vocabulary size matches the loaded tokenizer.
    model_arch = dict(model_arch)
    model_arch['n_words'] = tokenizer.get_token_size()
    model_arch['n_class'] = None

    log_dir, model_dir, token_dir = create_log_model(
        args, model_arch.get("model", None)
    )

    if not torch.cuda.is_available() or args.device < 0:
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.device}')

    fix_seed(args.seed)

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

    if args.checkpoint != '':
        weight = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(weight)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    lr_scher = ExponentialLR(optimizer, args.lrgamma)
    best_cov, best_ep = None, None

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
            warmup=(ep < args.warmup)
        )
        log_info['train_loss'].append(loss)

        test_acc = eval_g2s(
            loader=test_loader, model=model, tokenizer=tokenizer,
            pad='<PAD>', end='<END>', device=device, unk="<UNK>"
        )

        log_info['test_metric'].append(test_acc)

        print('[TRAIN]', log_info['train_loss'][-1])
        print('[TEST]', log_info['test_metric'][-1])

        if ep >= args.warmup:
            lr_scher.step()
            print('[Lr]', lr_scher.get_last_lr())

        with open(log_dir, 'w') as Fout:
            json.dump(log_info, Fout, indent=4)

        if best_cov is None or test_acc > best_cov:
            best_cov, best_ep = test_acc, ep
            torch.save(model.state_dict(), model_dir)

        if (
            args.early_stop >= 5
            and ep + 1 >= max(args.kill_protect, args.early_stop)
        ):
            if check_early_stop(log_info['test_metric'][-args.early_stop:]):
                break

    print('[BEST RECON EP]', best_ep)
    print('[BEST RECON]', log_info['test_metric'][best_ep])
