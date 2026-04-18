from utils.chemistry_parse import canonical_smiles
import numpy as np
import argparse
from tqdm import tqdm
import os
import json

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--path', required=True, type=str,
        help='the path for file storing result'
    )
    parser.add_argument(
        '--beam', type=int, default=None,
        help='optional max beam for searching; default is max(--top_k)'
    )
    parser.add_argument(
        '--top_k', nargs='+', type=int, default=[1, 3, 5, 10],
        help='top-k values to report, e.g. --top_k 1 3 5 10'
    )

    args = parser.parse_args()
    top_k = sorted(set(args.top_k))
    if not top_k or any(x <= 0 for x in top_k):
        raise ValueError('--top_k should be positive integers')
    beam = max(top_k) if args.beam is None else max(args.beam, max(top_k))

    answers, targs = [], None
    for x in os.listdir(args.path):
        if x.endswith('.json'):
            with open(os.path.join(args.path, x)) as Fin:
                INFO = json.load(Fin)
            targs = INFO['args']
            answers.extend(INFO['answer'])

    topks = []
    for single in tqdm(answers):
        real_ans = single['answer']
        opt = np.zeros(beam)
        for idx, x in enumerate(single['prediction']['answer']):
            if idx >= beam:
                continue
            x = canonical_smiles(x)
            if x == real_ans:
                opt[idx:] = 1
                break

        topks.append(opt)
    topks = np.stack(topks, axis=0)
    topk_acc = np.mean(topks, axis=0)

    print(f'[args]\n{targs}')
    for i in top_k:
        print(f'[TOP {i}]', topk_acc[i - 1])
