import argparse
import json
import os

from rdkit import Chem
from tqdm import tqdm

from utils.tokenlizer import smi_tokenizer as tokenize_smiles


def iter_result_json_paths(data_path):
    for name in os.listdir(data_path):
        if name.endswith(".json"):
            yield os.path.join(data_path, name)


def load_answers_from_folder(data_path):
    answers = []
    used_files = []
    for path in sorted(iter_result_json_paths(data_path)):
        with open(path) as fin:
            info = json.load(fin)
        if "answer" not in info or not isinstance(info["answer"], list):
            continue
        answers.extend(info["answer"])
        used_files.append(path)
    return answers, used_files


def smi_tokenizer(smi):
    normalized_smi = smi.replace("->", "-").replace("<-", "-")
    return " ".join(tokenize_smiles(normalized_smi, strict=True))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Prepare round-trip input from an inference result folder."
    )
    parser.add_argument(
        "--data_path",
        required=True,
        type=str,
        help="folder containing inference result json files",
    )
    parser.add_argument(
        "--output_folder",
        required=True,
        type=str,
        help="folder to save index.json and src.txt",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    os.makedirs(args.output_folder, exist_ok=True)
    answers, used_files = load_answers_from_folder(args.data_path)
    if len(used_files) == 0:
        raise ValueError(
            f"no valid inference json found in {args.data_path}"
        )

    queries = []
    srcs = []
    for line in tqdm(answers):
        prediction = line.get("prediction", {})
        pred_answers = prediction.get("answer", [])
        this_index = []
        for smi in pred_answers:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                this_index.append(-1)
                continue
            cano = Chem.MolToSmiles(mol)
            this_index.append(len(srcs))
            srcs.append(smi_tokenizer(cano))

        queries.append(
            {
                "query": line.get("query", None),
                "idx": line.get("idx", None),
                "rxn_class": line.get("rxn_class", None),
                "answer_index": this_index,
            }
        )

    out_index = os.path.join(args.output_folder, "index.json")
    out_src = os.path.join(args.output_folder, "src.txt")

    with open(out_index, "w") as fout:
        json.dump(queries, fout, indent=4)

    with open(out_src, "w") as fout:
        for x in srcs:
            fout.write(x + "\n")

    print(f"[INFO] json files: {len(used_files)}")
    print(f"[INFO] samples: {len(answers)}")
    print(f"[INFO] src lines: {len(srcs)}")
    print(f"[INFO] saved: {out_index}")
    print(f"[INFO] saved: {out_src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
