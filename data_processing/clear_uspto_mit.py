"""
Filter USPTO-MIT reaction data with multiprocessing.

Compared with the legacy MIT preprocessing, this version:
1. reads train.txt, valid.txt, and test.txt from one input directory
2. does not remap by product canonical atom order
3. still assigns missing/non-product reactant atom-maps above product max map
4. validates reactions with the current MIT datacheck rules
5. optionally reproduces the single-product-only UAlign dataset variant
"""

import argparse
import csv
import json
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

from rdkit import Chem, RDLogger


REACTION_COL = "reactants>reagents>production"
CATEGORY_ORDER = [
    "multiple_product_molecules",
    "same_react_prod",
    "small_product_heavy_atoms",
    "product_missing_atom_map",
    "product_map_mismatch_or_symbol_mismatch",
    "duplicated_atom_mapping",
]
EXTRA_CATEGORY_ORDER = [
    "invalid_reaction_format",
    "invalid_reactant_smiles",
    "invalid_product_smiles",
]
ALL_CATEGORY_ORDER = CATEGORY_ORDER + EXTRA_CATEGORY_ORDER


def disable_rdkit_log():
    RDLogger.DisableLog("rdApp.*")


def atom_identity(atom):
    return atom.GetSymbol(), atom.GetIsotope()


def collect_map_details(mol):
    map_to_infos = defaultdict(list)
    missing_atoms = []
    for atom in mol.GetAtoms():
        atom_map = atom.GetAtomMapNum()
        atom_info = {
            "atom_idx": atom.GetIdx(),
            "symbol": atom.GetSymbol(),
            "isotope": atom.GetIsotope(),
            "atom_map": atom_map,
        }
        if atom_map <= 0:
            missing_atoms.append(atom_info)
            continue
        map_to_infos[atom_map].append(atom_identity(atom))

    duplicated = {
        atom_map: [list(info) for info in infos]
        for atom_map, infos in map_to_infos.items()
        if len(infos) > 1
    }
    return map_to_infos, missing_atoms, duplicated


def extract_reaction_from_line(line):
    tokens = line.split()
    if not tokens:
        return None
    return tokens[0].strip()


def has_multiple_product_molecules(reaction):
    if reaction.count(">>") != 1:
        return False
    _, product = reaction.split(">>")
    return "." in product


def add_all_amap_global(rxn_smi):
    if rxn_smi.count(">>") != 1:
        raise ValueError("reaction should contain exactly one >> separator")
    reactants, product = rxn_smi.split(">>")

    product_mol = Chem.MolFromSmiles(product)
    reactant_mol = Chem.MolFromSmiles(reactants)
    if product_mol is None or reactant_mol is None:
        raise ValueError("invalid smiles in reaction")

    product_maps = {
        atom.GetAtomMapNum()
        for atom in product_mol.GetAtoms()
        if atom.GetAtomMapNum() > 0
    }
    max_amap = max(product_maps) if product_maps else 0

    # Global counter over all reactant atoms, even across multi-molecule reactants.
    for atom in reactant_mol.GetAtoms():
        atom_map = atom.GetAtomMapNum()
        if atom_map <= 0 or atom_map not in product_maps:
            max_amap += 1
            atom.SetAtomMapNum(max_amap)

    reactants_updated = Chem.MolToSmiles(reactant_mol)
    return f"{reactants_updated}>>{product}"


def clear_useless_part(reaction):
    reactants, product = reaction.split(">>")
    product_mol = Chem.MolFromSmiles(product)
    if product_mol is None:
        return reaction
    product_maps = set(atom.GetAtomMapNum() for atom in product_mol.GetAtoms())

    kept_reactants = []
    for reactant in reactants.split("."):
        reactant_mol = Chem.MolFromSmiles(reactant)
        if reactant_mol is None:
            return reaction
        reactant_maps = set(atom.GetAtomMapNum() for atom in reactant_mol.GetAtoms())
        if len(product_maps & reactant_maps) == 0:
            continue
        kept_reactants.append(reactant)
    return f"{'.'.join(kept_reactants)}>>{product}"


def analyze_reaction(reaction):
    if reaction.count(">>") != 1:
        return [("invalid_reaction_format", {"reason": "expected one >>"})]

    reactant_smiles, product_smiles = reaction.split(">>")
    reactant_mol = Chem.MolFromSmiles(reactant_smiles)
    if reactant_mol is None:
        return [("invalid_reactant_smiles", {"reactant_smiles": reactant_smiles})]

    product_mol = Chem.MolFromSmiles(product_smiles)
    if product_mol is None:
        return [("invalid_product_smiles", {"product_smiles": product_smiles})]

    invalids = []

    canonical_reactant = Chem.MolToSmiles(reactant_mol, canonical=True)
    canonical_product = Chem.MolToSmiles(product_mol, canonical=True)
    if canonical_reactant == canonical_product:
        invalids.append(
            (
                "same_react_prod",
                {
                    "canonical_reactant": canonical_reactant,
                    "canonical_product": canonical_product,
                },
            )
        )

    product_heavy_atom_count = product_mol.GetNumHeavyAtoms()
    if product_heavy_atom_count < 5:
        invalids.append(
            ("small_product_heavy_atoms", {"product_heavy_atom_count": product_heavy_atom_count})
        )

    reactant_map_to_infos, _, reactant_duplicates = collect_map_details(reactant_mol)
    _, product_missing_atoms, product_duplicates = collect_map_details(product_mol)

    if product_missing_atoms:
        invalids.append(
            (
                "product_missing_atom_map",
                {"missing_product_atoms": product_missing_atoms},
            )
        )

    mismatch_details = []
    for atom in product_mol.GetAtoms():
        atom_map = atom.GetAtomMapNum()
        if atom_map <= 0:
            continue
        product_identity = atom_identity(atom)
        reactant_infos = reactant_map_to_infos.get(atom_map)
        if reactant_infos is None:
            mismatch_details.append(
                {
                    "type": "missing_in_reactants",
                    "atom_idx": atom.GetIdx(),
                    "atom_map": atom_map,
                    "product_symbol": product_identity[0],
                    "product_isotope": product_identity[1],
                }
            )
            continue
        if product_identity not in reactant_infos:
            mismatch_details.append(
                {
                    "type": "symbol_or_isotope_mismatch",
                    "atom_idx": atom.GetIdx(),
                    "atom_map": atom_map,
                    "product_symbol": product_identity[0],
                    "product_isotope": product_identity[1],
                    "reactant_candidates": [
                        {"symbol": info[0], "isotope": info[1]}
                        for info in reactant_infos
                    ],
                }
            )

    if mismatch_details:
        invalids.append(
            (
                "product_map_mismatch_or_symbol_mismatch",
                {"mismatch_details": mismatch_details[:50], "mismatch_count": len(mismatch_details)},
            )
        )

    if reactant_duplicates or product_duplicates:
        invalids.append(
            (
                "duplicated_atom_mapping",
                {
                    "reactant_duplicated_atom_maps": reactant_duplicates,
                    "product_duplicated_atom_maps": product_duplicates,
                },
            )
        )

    return invalids


def process_chunk(chunk, single_product_only=False):
    disable_rdkit_log()
    valid_reactions = []
    stats = Counter()
    invalid_examples = {category: [] for category in ALL_CATEGORY_ORDER}

    for row in chunk:
        stats["total"] += 1
        reaction = extract_reaction_from_line(row["line"])
        if reaction is None:
            stats["invalid_reaction_format"] += 1
            if len(invalid_examples["invalid_reaction_format"]) < 20:
                invalid_examples["invalid_reaction_format"].append(
                    {"line_number": row["line_number"], "reason": "empty_or_no_token"}
                )
            continue

        if single_product_only and has_multiple_product_molecules(reaction):
            category = "multiple_product_molecules"
            stats["invalid_unique"] += 1
            stats[category] += 1
            if len(invalid_examples[category]) < 20:
                invalid_examples[category].append(
                    {
                        "line_number": row["line_number"],
                        "reaction": reaction,
                        "details": {
                            "reason": "product contains multiple molecular components"
                        },
                    }
                )
            continue

        try:
            reaction = add_all_amap_global(reaction)
            reaction = clear_useless_part(reaction)
        except Exception as exc:
            stats["invalid_reaction_format"] += 1
            if len(invalid_examples["invalid_reaction_format"]) < 20:
                invalid_examples["invalid_reaction_format"].append(
                    {
                        "line_number": row["line_number"],
                        "reaction": reaction,
                        "reason": str(exc),
                    }
                )
            continue

        invalids = analyze_reaction(reaction)
        if not invalids:
            valid_reactions.append(reaction)
            stats["valid"] += 1
            continue

        stats["invalid_unique"] += 1
        for category, detail in invalids:
            stats[category] += 1
            if len(invalid_examples[category]) < 20:
                invalid_examples[category].append(
                    {
                        "line_number": row["line_number"],
                        "reaction": reaction,
                        "details": detail,
                    }
                )

    return {
        "valid_reactions": valid_reactions,
        "stats": dict(stats),
        "invalid_examples": invalid_examples,
    }


def chunked_lines(txt_path, chunk_size):
    with txt_path.open("r", encoding="utf-8") as fin:
        chunk = []
        for line_number, line in enumerate(fin, start=1):
            if not line.strip():
                continue
            chunk.append({"line_number": line_number, "line": line.rstrip("\n")})
            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk


def merge_invalid_examples(target, incoming):
    for category in ALL_CATEGORY_ORDER:
        room = 20 - len(target[category])
        if room > 0:
            target[category].extend(incoming[category][:room])


def sanitize_stats(stats):
    summary = {
        "total": int(stats.get("total", 0)),
        "valid": int(stats.get("valid", 0)),
        "invalid_unique": int(stats.get("invalid_unique", 0)),
    }
    for category in ALL_CATEGORY_ORDER:
        summary[category] = int(stats.get(category, 0))
    return summary


def run_part(
    input_txt,
    output_csv,
    workers,
    chunk_size,
    id_marker,
    single_product_only=False,
):
    stats_total = Counter()
    invalid_examples_total = {category: [] for category in ALL_CATEGORY_ORDER}
    start_time = time.time()

    with output_csv.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=["id", "class", REACTION_COL],
        )
        writer.writeheader()

        chunks = chunked_lines(input_txt, chunk_size)
        process_worker = partial(
            process_chunk,
            single_product_only=single_product_only,
        )
        if workers == 1:
            iterator = map(process_worker, chunks)
        else:
            with mp.Pool(processes=workers, initializer=disable_rdkit_log) as pool:
                iterator = pool.imap(process_worker, chunks)

                for chunk_result in iterator:
                    stats_total.update(chunk_result["stats"])
                    merge_invalid_examples(
                        invalid_examples_total,
                        chunk_result["invalid_examples"],
                    )
                    for reaction in chunk_result["valid_reactions"]:
                        id_marker += 1
                        writer.writerow(
                            {
                                "id": f"mit_{id_marker}",
                                "class": -1,
                                REACTION_COL: reaction,
                            }
                        )
                    elapsed = time.time() - start_time
                    print(
                        f"[INFO] {input_txt.name}: processed={stats_total.get('total', 0)} "
                        f"valid={stats_total.get('valid', 0)} elapsed_sec={elapsed:.1f}",
                        flush=True,
                    )
                return id_marker, sanitize_stats(stats_total), invalid_examples_total

        for chunk_result in iterator:
            stats_total.update(chunk_result["stats"])
            merge_invalid_examples(
                invalid_examples_total,
                chunk_result["invalid_examples"],
            )
            for reaction in chunk_result["valid_reactions"]:
                id_marker += 1
                writer.writerow(
                    {
                        "id": f"mit_{id_marker}",
                        "class": -1,
                        REACTION_COL: reaction,
                    }
                )
            elapsed = time.time() - start_time
            print(
                f"[INFO] {input_txt.name}: processed={stats_total.get('total', 0)} "
                f"valid={stats_total.get('valid', 0)} elapsed_sec={elapsed:.1f}",
                flush=True,
            )

    return id_marker, sanitize_stats(stats_total), invalid_examples_total


def build_parser():
    parser = argparse.ArgumentParser(
        description="Canonicalize and filter the three USPTO-MIT data splits."
    )
    parser.add_argument(
        "--input_folder",
        required=True,
        help="Directory containing MIT raw split files: train.txt, valid.txt, test.txt",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to write canonicalized_raw_{train,val,test}.csv",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(mp.cpu_count() - 1, 1),
        help="Worker processes for chunked preprocessing.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2000,
        help="Number of raw lines per multiprocessing task.",
    )
    parser.add_argument(
        "--single_product_only",
        action="store_true",
        help=(
            "exclude reactions whose product contains multiple molecular "
            "components, reproducing the UAlign-style single-product variant"
        ),
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    disable_rdkit_log()
    input_dir = Path(args.input_folder)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    id_marker = 0
    all_part_summary = {}
    split_map = [("train", "train"), ("valid", "val"), ("test", "test")]

    for part_name, out_suffix in split_map:
        input_txt = input_dir / f"{part_name}.txt"
        if not input_txt.exists():
            raise FileNotFoundError(f"Missing required split file: {input_txt}")

        output_csv = output_dir / f"canonicalized_raw_{out_suffix}.csv"
        id_marker, part_stats, part_examples = run_part(
            input_txt=input_txt,
            output_csv=output_csv,
            workers=args.workers,
            chunk_size=args.chunk_size,
            id_marker=id_marker,
            single_product_only=args.single_product_only,
        )
        invalid_json = output_dir / f"invalid_{out_suffix}.json"
        invalid_json.write_text(
            json.dumps(
                {
                    "part": part_name,
                    "input_file": str(input_txt),
                    "single_product_only": args.single_product_only,
                    "stats": part_stats,
                    "invalid_examples": part_examples,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        all_part_summary[part_name] = {
            "input_file": str(input_txt),
            "output_file": str(output_csv),
            "invalid_file": str(invalid_json),
            "single_product_only": args.single_product_only,
            "stats": part_stats,
        }
        print(f"[INFO] finished part={part_name} output={output_csv}")
        print(f"[INFO] invalid samples written to {invalid_json}")
        print(f"[INFO] stats={json.dumps(part_stats, ensure_ascii=False)}")

    summary_path = output_dir / "canonicalize_mit_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "input_dir": str(input_dir),
                "output_dir": str(output_dir),
                "workers": args.workers,
                "chunk_size": args.chunk_size,
                "single_product_only": args.single_product_only,
                "total_ids": id_marker,
                "parts": all_part_summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[INFO] summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
