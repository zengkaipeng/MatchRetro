import argparse
import json

import numpy as np
from tqdm import tqdm

from utils.chemistry_parse import canonical_smiles, clear_map_number


def build_parser():
    parser = argparse.ArgumentParser("Evaluate round-trip prediction accuracy")
    parser.add_argument("--query_file", required=True)
    parser.add_argument("--prediction_file", required=True)
    parser.add_argument("--beams", type=int, default=10)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    with open(args.query_file) as fin:
        query_info = json.load(fin)
    with open(args.prediction_file) as fin:
        round_predictions = fin.readlines()

    round_predictions = [
        canonical_smiles(value.replace(" ", "").replace("\n", ""))
        for value in tqdm(round_predictions)
    ]

    round_accuracy = []
    for record in tqdm(query_info):
        result = np.zeros(args.beams)
        standard_product = clear_map_number(record["query"].split(">>")[1])
        for index, prediction_index in enumerate(record["answer_index"]):
            if index >= args.beams:
                break
            if (
                prediction_index != -1
                and round_predictions[prediction_index] == standard_product
            ):
                result[index] = 1
        round_accuracy.append(result)

    round_accuracy = np.stack(round_accuracy, axis=0)
    for value in [1, 3, 5, 10, 20, 50]:
        if value > args.beams:
            break
        print(f"[Top-{value} round trip]", round_accuracy[:, :value].mean())


if __name__ == "__main__":
    main()
