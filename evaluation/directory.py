import argparse
import json
import os

import numpy as np
from tqdm import tqdm

from utils.chemistry_parse import canonical_smiles


def build_parser():
    parser = argparse.ArgumentParser(
        "Evaluate a directory of sharded inference JSON files"
    )
    parser.add_argument(
        "--path", required=True, type=str,
        help="directory containing result JSON files"
    )
    parser.add_argument(
        "--beam",
        type=int,
        default=None,
        help="optional max beam for searching; default is max(--top_k)",
    )
    parser.add_argument(
        "--top_k",
        nargs="+",
        type=int,
        default=[1, 3, 5, 10],
        help="top-k values to report, e.g. --top_k 1 3 5 10",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="optional path for a JSON summary of the reported accuracies",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    top_k = sorted(set(args.top_k))
    if not top_k or any(value <= 0 for value in top_k):
        raise ValueError("--top_k should be positive integers")
    beam = max(top_k) if args.beam is None else max(args.beam, max(top_k))

    answers, inference_args = [], None
    for filename in os.listdir(args.path):
        if not filename.endswith(".json") or \
                filename == os.path.basename(args.output_json or ""):
            continue
        with open(os.path.join(args.path, filename)) as fin:
            info = json.load(fin)
        inference_args = info["args"]
        answers.extend(info["answer"])

    topks = []
    for record in tqdm(answers):
        real_answer = record["answer"]
        result = np.zeros(beam)
        for index, prediction in enumerate(record["prediction"]["answer"]):
            if index >= beam:
                continue
            if canonical_smiles(prediction) == real_answer:
                result[index:] = 1
                break
        topks.append(result)

    topk_accuracy = np.mean(np.stack(topks, axis=0), axis=0)
    print(f"[args]\n{inference_args}")
    result = {
        "path": args.path,
        "top_k": {
            str(value): float(topk_accuracy[value - 1]) for value in top_k
        },
        "num_records": len(answers),
        "inference_args": inference_args,
    }
    for value in top_k:
        print(f"[TOP {value}]", topk_accuracy[value - 1])
    if args.output_json:
        with open(args.output_json, "w") as fout:
            json.dump(result, fout, indent=2)


if __name__ == "__main__":
    main()
