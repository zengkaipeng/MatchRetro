import argparse
import json
import os
from pathlib import Path

from rdkit import Chem, rdBase

from utils.tokenlizer import smi_tokenizer


def _load_smiles_list(json_path: str):
    with open(json_path, "r") as fin:
        data = json.load(fin)
    if not isinstance(data, list):
        raise TypeError(f"{json_path} must contain a JSON list of SMILES")
    for idx, item in enumerate(data):
        if not isinstance(item, str):
            raise TypeError(
                f"{json_path}[{idx}] is not a string: {type(item).__name__}"
            )
    return data


def _try_parse_smiles(token: str):
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(token)
    except Exception:
        return None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return mol


def _pair_case_lower_runs(token: str):
    out = []
    i = 0
    changed = False
    while i < len(token):
        if "a" <= token[i] <= "z":
            j = i
            while j < len(token) and "a" <= token[j] <= "z":
                j += 1
            run = token[i:j]
            if len(run) >= 2:
                changed = True
                chars = []
                for k, ch in enumerate(run):
                    chars.append(ch.upper() if k % 2 == 0 else ch.lower())
                out.append("".join(chars))
            else:
                out.append(run)
            i = j
        else:
            out.append(token[i])
            i += 1
    if not changed:
        return None
    return "".join(out)


def _infer_atom_info(token: str):
    mol = _try_parse_smiles(token)
    if mol is None:
        mol = _try_parse_smiles(token.upper())
    if mol is None:
        pair_token = _pair_case_lower_runs(token)
        if pair_token is not None:
            mol = _try_parse_smiles(pair_token)
    if mol is None:
        return None
    atom = mol.GetAtoms()[0]
    return [atom.GetSymbol(), int(atom.GetIsotope())]


def _ring_tokens(max_ring_number):
    if max_ring_number < 0:
        raise ValueError("max_ring_number must be non-negative")
    tokens = {str(i) for i in range(1, min(max_ring_number, 9) + 1)}
    tokens.update(f"%{i}" for i in range(10, max_ring_number + 1))
    return tokens


def build_token_vocabulary(input_paths, max_ring_number=19):
    token_set = set()
    for path in input_paths:
        smiles_list = _load_smiles_list(path)
        for index, smi in enumerate(smiles_list):
            try:
                token_set.update(smi_tokenizer(smi, strict=True))
            except ValueError as exc:
                raise ValueError(f"{path}[{index}]: {exc}") from exc

    token_set.add(".")
    token_set.update(_ring_tokens(max_ring_number))
    tokens = sorted(token_set)
    return {
        "tokens": tokens,
        "token_to_symbols": {
            tok: _infer_atom_info(tok) for tok in tokens
        },
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Generate an isotope-aware token vocabulary from one or more "
            "SMILES-list JSON files."
        )
    )
    parser.add_argument(
        "--input_json",
        nargs="+",
        required=True,
        help="one or more input JSON files containing SMILES lists",
    )
    parser.add_argument(
        "--output_json",
        required=True,
        help="output tokenizer JSON path",
    )
    parser.add_argument(
        "--max_ring_number",
        type=int,
        default=19,
        help=(
            "include ring tokens from 1 through this number; use 10 for "
            "the historical USPTO-50K vocabulary contract"
        ),
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_ring_number < 0:
        parser.error("--max_ring_number must be non-negative")

    token_context = build_token_vocabulary(
        args.input_json,
        max_ring_number=args.max_ring_number,
    )

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w") as fout:
        json.dump(token_context, fout, indent=2, ensure_ascii=False)
    os.replace(temporary_path, output_path)
    print(f"[INFO] tokens: {len(token_context['tokens'])}")
    print(f"[INFO] saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
