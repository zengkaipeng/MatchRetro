import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.chemistry_parse import (
    make_multiple_randoms,
    make_multiple_randoms_single,
)
from utils.data_utils import load_moles


def _augment_one(args):
    smi, n_aug = args
    if "." in smi:
        return make_multiple_randoms(smi, n_aug)
    return make_multiple_randoms_single(smi, n_aug)


def main():
    parser = argparse.ArgumentParser("Build multi-randomized smiles dataset")
    parser.add_argument(
        "--data_path",
        required=True,
        type=str,
        help="csv path used for augmentation",
    )
    parser.add_argument(
        "--output_path",
        required=True,
        type=str,
        help="json output path",
    )
    parser.add_argument(
        "--n_aug",
        default=20,
        type=int,
        help="number of augmentations per smiles",
    )
    parser.add_argument(
        "--n_proc",
        default=4,
        type=int,
        help="number of multiprocessing workers",
    )
    args = parser.parse_args()

    if args.n_aug <= 0:
        raise ValueError("n_aug must be positive")
    if args.n_proc <= 0:
        raise ValueError("n_proc must be positive")

    moles, reacts = load_moles(args.data_path, part=None, verbose=True)
    all_smiles = moles + reacts
    tasks = [(x, args.n_aug) for x in all_smiles]

    augmented = []
    with mp.Pool(processes=args.n_proc) as pool:
        for aug_res in pool.imap_unordered(_augment_one, tasks):
            augmented.extend(aug_res)

    output_dir = os.path.dirname(args.output_path)
    if output_dir != "":
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output_path, "w") as fout:
        json.dump(augmented, fout, indent=2)


if __name__ == "__main__":
    main()
