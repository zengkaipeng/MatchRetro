import argparse
import json
import os
import re

from rdkit import Chem
from tqdm import tqdm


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
    pattern = (
        r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|"
        r"~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
    )
    regex = re.compile(pattern)
    smi = smi.replace('->', '-').replace('<-', '-')
    tokens = [tok for tok in regex.findall(smi)]
    assert smi == "".join(tokens), f"{smi}, {''.join(tokens)}"
    return " ".join(tokens)


def main():
    parser = argparse.ArgumentParser(
        "Prepare round input from inference result folder"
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
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
