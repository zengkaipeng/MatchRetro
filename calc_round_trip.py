import json
import argparse
from utils.chemistry_parse import canonical_smiles, clear_map_number
import numpy as np
from tqdm import tqdm

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--query_file', required=True)
    parser.add_argument('--prediction_file', required=True)
    parser.add_argument('--beams', type=int, default=10)
    args = parser.parse_args()

    with open(args.query_file) as Fin:
        qinfo = json.load(Fin)

    with open(args.prediction_file) as Fin:
        round_pred = Fin.readlines()

    round_pred = [
        canonical_smiles(x.replace(' ', '').replace('\n', ''))
        for x in tqdm(round_pred)
    ]

    round_acc = []

    for line in tqdm(qinfo):
        npline = np.zeros(args.beams)
        std_prod = clear_map_number(line['query'].split('>>')[1])
        for idx, x in enumerate(line['answer_index']):
            if idx >= args.beams:
                break
            if x != -1 and round_pred[x] == std_prod:
                npline[idx] = 1

        round_acc.append(npline)

    round_acc = np.stack(round_acc, axis=0)
    for i in [1, 3, 5, 10, 20, 50]:
        if i > args.beams:
            break
        print(f'[Top-{i} round trip]', round_acc[:, :i].mean())
