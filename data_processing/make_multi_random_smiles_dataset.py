import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from utils.chemistry_parse import (
    clear_map_number,
    make_multiple_randoms,
    make_multiple_randoms_single,
)
from utils.data_utils import load_moles


REACTION_COLUMN = "reactants>reagents>production"
MOLECULE_LOAD_CHUNK_SIZE = 10000


def _collect_molecule_chunk(reactions):
    moles, reacts = set(), set()
    for reaction in reactions:
        reactants, product = reaction.strip().split(">>")
        reactants = clear_map_number(reactants)
        product = clear_map_number(product)
        moles.update(reactants.split("."))
        moles.add(product)
        if "." in reactants:
            reacts.add(reactants)
    return moles, reacts, len(reactions)


def _load_moles_parallel(data_path, n_proc, chunk_size=MOLECULE_LOAD_CHUNK_SIZE):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    moles, reacts = set(), set()
    csv_chunks = pd.read_csv(
        data_path,
        usecols=[REACTION_COLUMN],
        chunksize=chunk_size,
    )
    reaction_chunks = (
        chunk[REACTION_COLUMN].tolist()
        for chunk in csv_chunks
    )

    with mp.Pool(processes=n_proc) as pool:
        with tqdm(desc="Loading molecules", unit="rows") as progress:
            for chunk_moles, chunk_reacts, row_count in pool.imap(
                _collect_molecule_chunk,
                reaction_chunks,
            ):
                moles.update(chunk_moles)
                reacts.update(chunk_reacts)
                progress.update(row_count)

    return sorted(moles), sorted(reacts)


def _augment_one(args):
    smi, n_aug, seed = args
    if "." in smi:
        return make_multiple_randoms(smi, n_aug, seed=seed)
    return make_multiple_randoms_single(smi, n_aug, seed=seed)


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Build a deterministic multi-randomized SMILES JSON corpus from "
            "a canonicalized reaction CSV."
        )
    )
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
        help="workers used for molecule loading and SMILES augmentation",
    )
    parser.add_argument(
        "--seed",
        default=2026,
        type=int,
        help="base seed for deterministic SMILES randomization",
    )
    return parser


def build_augmented_smiles(data_path, n_aug=20, n_proc=4, seed=2026):
    if n_aug <= 0:
        raise ValueError("n_aug must be positive")
    if n_proc <= 0:
        raise ValueError("n_proc must be positive")

    if n_proc == 1:
        moles, reacts = load_moles(data_path, part=None, verbose=True)
    else:
        moles, reacts = _load_moles_parallel(data_path, n_proc=n_proc)
    all_smiles = moles + reacts
    tasks = [
        (smi, n_aug, seed + index * 1000003)
        for index, smi in enumerate(all_smiles)
    ]

    if n_proc == 1:
        groups = map(_augment_one, tasks)
        return [smi for group in groups for smi in group]

    augmented = []
    with mp.Pool(processes=n_proc) as pool:
        for aug_res in pool.imap(_augment_one, tasks):
            augmented.extend(aug_res)
    return augmented


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.n_aug <= 0:
        parser.error("--n_aug must be positive")
    if args.n_proc <= 0:
        parser.error("--n_proc must be positive")

    augmented = build_augmented_smiles(
        args.data_path,
        n_aug=args.n_aug,
        n_proc=args.n_proc,
        seed=args.seed,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w") as fout:
        json.dump(augmented, fout, indent=2)
    os.replace(temporary_path, output_path)
    print(f"[INFO] SMILES: {len(augmented)}")
    print(f"[INFO] saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
