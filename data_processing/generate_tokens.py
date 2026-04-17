import argparse
import json
import os
import sys
from pathlib import Path

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.tokenlizer import smi_tokenizer

EXTRA_RING_TOKENS = {str(i) for i in range(1, 10)} | {
    f"%{i}" for i in range(10, 20)
}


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


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate token vocabulary JSON from one or more SMILES-list JSON "
            "files. Usage: provide >=1 input JSON and 1 output JSON path."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help=(
            "Positional args: <input_json_1> ... <input_json_n> <output_json>. "
            "Need at least 2 paths."
        ),
    )
    args = parser.parse_args()

    if len(args.paths) < 2:
        parser.print_help()
        print(
            "\nHint: pass at least one input dataset json plus one output json."
        )
        return 1

    input_paths = args.paths[:-1]
    output_path = args.paths[-1]

    token_set = set()
    for path in input_paths:
        smiles_list = _load_smiles_list(path)
        for smi in smiles_list:
            token_set.update(smi_tokenizer(smi))

    token_set.add(".")
    token_set.update(EXTRA_RING_TOKENS)
    tokens = sorted(list(token_set))
    token_to_symbols = {tok: _infer_atom_info(tok) for tok in tokens}

    output_dir = os.path.dirname(output_path)
    if output_dir != "":
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w") as fout:
        json.dump(
            {
                "tokens": tokens,
                "token_to_symbols": token_to_symbols,
            },
            fout,
            indent=2,
            ensure_ascii=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
