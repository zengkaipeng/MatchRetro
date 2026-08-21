import argparse
import csv
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path
import time

from rdkit import Chem, RDLogger


REACTION_COL = "reactants>reagents>production"
INVALID_CATEGORY_ORDER = [
    "small_product_heavy_atoms",
    "same_react_prod",
    "product_missing_atom_map",
    "product_map_mismatch_or_symbol_mismatch",
    "duplicated_atom_mapping",
]
EXTRA_CATEGORY_ORDER = [
    "invalid_reaction_format",
    "invalid_reactant_smiles",
    "invalid_product_smiles",
]
ALL_CATEGORY_ORDER = INVALID_CATEGORY_ORDER + EXTRA_CATEGORY_ORDER


def disable_rdkit_log():
    RDLogger.DisableLog("rdApp.*")


def atom_identity(atom):
    return atom.GetSymbol(), atom.GetIsotope()


def collect_map_identities(mol):
    map_to_identities = {}
    duplicate_infos = []
    counter = Counter()

    for atom in mol.GetAtoms():
        atom_map = atom.GetAtomMapNum()
        if atom_map <= 0:
            continue
        counter[atom_map] += 1
        identity = atom_identity(atom)
        if atom_map in map_to_identities:
            duplicate_infos.append({
                "atom_map": atom_map,
                "atom_idx": atom.GetIdx(),
                "symbol": identity[0],
                "isotope": identity[1],
            })
            continue
        map_to_identities[atom_map] = identity

    duplicated_maps = {
        atom_map: count for atom_map, count in counter.items() if count > 1
    }
    return map_to_identities, duplicated_maps, duplicate_infos


def analyze_reaction(row_number, row):
    reaction = row.get(REACTION_COL, "").strip()
    if reaction.count(">>") != 1:
        return [("invalid_reaction_format", {
            "reason": "reaction should contain exactly one >> separator",
            "reaction": reaction,
        })]

    reactant_smiles, product_smiles = reaction.split(">>")
    reactant_mol = Chem.MolFromSmiles(reactant_smiles)
    if reactant_mol is None:
        return [("invalid_reactant_smiles", {
            "reactant_smiles": reactant_smiles,
            "product_smiles": product_smiles,
        })]

    product_mol = Chem.MolFromSmiles(product_smiles)
    if product_mol is None:
        return [("invalid_product_smiles", {
            "reactant_smiles": reactant_smiles,
            "product_smiles": product_smiles,
        })]

    invalids = []

    if product_mol.GetNumHeavyAtoms() < 5:
        invalids.append(("small_product_heavy_atoms", {
            "product_heavy_atom_count": product_mol.GetNumHeavyAtoms(),
        }))

    canonical_reactant = Chem.MolToSmiles(reactant_mol, canonical=True)
    canonical_product = Chem.MolToSmiles(product_mol, canonical=True)
    if canonical_reactant == canonical_product:
        invalids.append(("same_react_prod", {
            "canonical_reactant": canonical_reactant,
            "canonical_product": canonical_product,
        }))

    product_missing_atoms = []
    for atom in product_mol.GetAtoms():
        if atom.GetAtomMapNum() <= 0:
            product_missing_atoms.append({
                "atom_idx": atom.GetIdx(),
                "symbol": atom.GetSymbol(),
                "isotope": atom.GetIsotope(),
            })
    if product_missing_atoms:
        invalids.append(("product_missing_atom_map", {
            "missing_product_atoms": product_missing_atoms,
        }))

    reactant_maps, reactant_duplicates, reactant_duplicate_infos = (
        collect_map_identities(reactant_mol)
    )
    product_maps, product_duplicates, product_duplicate_infos = (
        collect_map_identities(product_mol)
    )
    if reactant_duplicates or product_duplicates:
        invalids.append(("duplicated_atom_mapping", {
            "reactant_duplicated_atom_maps": reactant_duplicates,
            "reactant_duplicate_atoms": reactant_duplicate_infos[:20],
            "product_duplicated_atom_maps": product_duplicates,
            "product_duplicate_atoms": product_duplicate_infos[:20],
        }))

    mismatch_details = []
    for atom in product_mol.GetAtoms():
        atom_map = atom.GetAtomMapNum()
        if atom_map <= 0:
            continue
        product_identity = atom_identity(atom)
        reactant_identity = reactant_maps.get(atom_map)
        if reactant_identity is None:
            mismatch_details.append({
                "type": "missing_in_reactants",
                "atom_map": atom_map,
                "atom_idx": atom.GetIdx(),
                "product_symbol": product_identity[0],
                "product_isotope": product_identity[1],
            })
            continue
        if reactant_identity != product_identity:
            mismatch_details.append({
                "type": "symbol_or_isotope_mismatch",
                "atom_map": atom_map,
                "atom_idx": atom.GetIdx(),
                "product_symbol": product_identity[0],
                "product_isotope": product_identity[1],
                "reactant_symbol": reactant_identity[0],
                "reactant_isotope": reactant_identity[1],
            })
    if mismatch_details:
        invalids.append(("product_map_mismatch_or_symbol_mismatch", {
            "mismatch_count": len(mismatch_details),
            "mismatch_preview": mismatch_details[:20],
        }))

    return invalids


def process_chunk(chunk):
    disable_rdkit_log()
    valid_rows = []
    invalid_records = {category: [] for category in ALL_CATEGORY_ORDER}
    invalid_all_rows = []
    stats = Counter()

    for row_number, row in chunk:
        stats["total_rows"] += 1
        invalids = analyze_reaction(row_number, row)
        if not invalids:
            valid_rows.append(row)
            stats["valid_rows"] += 1
            continue

        stats["invalid_rows_unique"] += 1
        invalid_categories = []
        for category, details in invalids:
            stats[category] += 1
            invalid_categories.append(category)
            invalid_records[category].append({
                "row_number": row_number,
                "row": row,
                "details": details,
            })
        invalid_all_rows.append({
            "row_number": row_number,
            "row": row,
            "invalid_categories": invalid_categories,
            "details_by_category": {
                category: details for category, details in invalids
            },
        })

    return {
        "valid_rows": valid_rows,
        "invalid_records": invalid_records,
        "invalid_all_rows": invalid_all_rows,
        "stats": dict(stats),
    }


def chunked_rows(csv_path, chunk_size):
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or REACTION_COL not in reader.fieldnames:
            raise ValueError(
                f"{csv_path} does not contain required column {REACTION_COL!r}"
            )
        chunk = []
        for row_number, row in enumerate(reader, start=2):
            chunk.append((row_number, row))
            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk


def sanitize_stats(stats):
    summary = {
        "total_rows": int(stats.get("total_rows", 0)),
        "valid_rows": int(stats.get("valid_rows", 0)),
        "invalid_rows_unique": int(stats.get("invalid_rows_unique", 0)),
    }
    for category in ALL_CATEGORY_ORDER:
        summary[category] = int(stats.get(category, 0))
    return summary


def invalid_writer_fieldnames(input_fieldnames):
    return ["row_number", "invalid_categories", "invalid_details"] + list(
        input_fieldnames
    )


def write_invalid_row(writer, input_fieldnames, record, invalid_categories):
    out_row = {
        "row_number": record["row_number"],
        "invalid_categories": "|".join(invalid_categories),
        "invalid_details": json.dumps(
            record["details"] if "details" in record else record["details_by_category"],
            ensure_ascii=False,
            sort_keys=True,
        ),
    }
    out_row.update({field: record["row"].get(field, "") for field in input_fieldnames})
    writer.writerow(out_row)


def run_clean(input_csv, output_dir, workers, chunk_size):
    disable_rdkit_log()
    input_csv = Path(input_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_path = output_dir / f"canonicalized_{input_csv.name}"
    invalid_dir = output_dir / f"invalid_{input_csv.stem}"
    invalid_dir.mkdir(parents=True, exist_ok=True)

    with input_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or REACTION_COL not in reader.fieldnames:
            raise ValueError(
                f"{input_csv} does not contain required column {REACTION_COL!r}"
            )
        fieldnames = list(reader.fieldnames)

    category_handles = {}
    category_writers = {}
    invalid_all_path = invalid_dir / "invalid_all.csv"
    invalid_all_handle = invalid_all_path.open(
        "w", encoding="utf-8", newline=""
    )
    invalid_all_writer = csv.DictWriter(
        invalid_all_handle,
        fieldnames=invalid_writer_fieldnames(fieldnames),
    )
    invalid_all_writer.writeheader()

    for category in ALL_CATEGORY_ORDER:
        handle = (invalid_dir / f"{category}.csv").open(
            "w", encoding="utf-8", newline=""
        )
        writer = csv.DictWriter(
            handle,
            fieldnames=invalid_writer_fieldnames(fieldnames),
        )
        writer.writeheader()
        category_handles[category] = handle
        category_writers[category] = writer

    total_stats = Counter()
    start_time = time.time()
    processed_rows = 0

    try:
        with clean_path.open("w", encoding="utf-8", newline="") as clean_handle:
            clean_writer = csv.DictWriter(clean_handle, fieldnames=fieldnames)
            clean_writer.writeheader()

            if workers == 1:
                result_iter = map(
                    process_chunk, chunked_rows(input_csv, chunk_size)
                )
            else:
                pool = mp.Pool(processes=workers, initializer=disable_rdkit_log)
                result_iter = pool.imap(
                    process_chunk, chunked_rows(input_csv, chunk_size)
                )

            try:
                for chunk_result in result_iter:
                    total_stats.update(chunk_result["stats"])
                    processed_rows += chunk_result["stats"].get("total_rows", 0)
                    elapsed = time.time() - start_time
                    print(
                        f"processed_rows={processed_rows} elapsed_sec={elapsed:.1f}",
                        flush=True,
                    )

                    for row in chunk_result["valid_rows"]:
                        clean_writer.writerow(row)

                    for category, records in chunk_result["invalid_records"].items():
                        writer = category_writers[category]
                        for record in records:
                            write_invalid_row(
                                writer,
                                fieldnames,
                                record,
                                [category],
                            )

                    for record in chunk_result["invalid_all_rows"]:
                        write_invalid_row(
                            invalid_all_writer,
                            fieldnames,
                            record,
                            record["invalid_categories"],
                        )
            finally:
                if workers != 1:
                    pool.close()
                    pool.join()
    finally:
        invalid_all_handle.close()
        for handle in category_handles.values():
            handle.close()

    summary = {
        "input_csv": str(input_csv),
        "output_csv": str(clean_path),
        "invalid_dir": str(invalid_dir),
        "workers": workers,
        "chunk_size": chunk_size,
        "stats": sanitize_stats(total_stats),
    }
    (invalid_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary_lines = [
        f"input_csv: {summary['input_csv']}",
        f"output_csv: {summary['output_csv']}",
        f"invalid_dir: {summary['invalid_dir']}",
        f"workers: {workers}",
        f"chunk_size: {chunk_size}",
        "",
    ]
    for key, value in summary["stats"].items():
        summary_lines.append(f"{key}: {value}")
    (invalid_dir / "summary.txt").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Filter invalid USPTO-full or USPTO-50k reaction csv files."
    )
    parser.add_argument(
        "--input_csv",
        required=True,
        help="Path to a single input csv file.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to store canonicalized_{fname} and invalid_{stem}/.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(mp.cpu_count() - 1, 1),
        help="Number of worker processes.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2000,
        help="Number of rows per multiprocessing task.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    summary = run_clean(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        workers=args.workers,
        chunk_size=args.chunk_size,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
