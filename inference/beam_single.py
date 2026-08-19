import argparse
import json

from torch.utils.data import DataLoader

from utils.Dataset import InferenceDataset2D
from inference.runtime import (
    add_beam_arguments,
    add_generation_arguments,
    add_model_bundle_arguments,
    load_inference_runtime,
    resolve_inference_arguments,
    run_beam_decode,
)
from inference.rerank import rerank_predictions


def build_parser():
    parser = argparse.ArgumentParser(
        "Single-product beam-search inference for MatchRetro and UAlign"
    )
    add_model_bundle_arguments(parser)
    parser.add_argument(
        "--product_smiles",
        type=str,
        required=True,
        help="single product SMILES string",
    )
    parser.add_argument(
        "--input_class",
        type=int,
        default=-1,
        help="reaction class id when --num_class is greater than 0",
    )
    add_generation_arguments(parser, num_workers_default=0)
    add_beam_arguments(parser)
    parser.add_argument(
        "--org_output",
        action="store_true",
        help="keep raw strings for rerank (do not canonicalize/filter invalid)",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="",
        help="optional json path to save output",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    resolve_inference_arguments(parser, args)
    print(args)

    runtime = load_inference_runtime(args)
    if runtime.use_rxn_class and args.input_class < 0:
        parser.error(
            "this model requires a reaction class; provide --input_class"
        )
    if (
        runtime.use_rxn_class
        and args.input_class >= int(runtime.model_arch["n_class"])
    ):
        parser.error(
            "--input_class must be in "
            f"[0, {int(runtime.model_arch['n_class']) - 1}]"
        )

    rxn_class = args.input_class if runtime.use_rxn_class else None
    raw_info = {
        "reactants>reagents>production": f">>{args.product_smiles}",
        "id": 1,
        "class": rxn_class,
        "answer": None,
    }
    dataset = InferenceDataset2D(
        products=[args.product_smiles],
        aug_time=args.aug_time,
        rxn_class=[rxn_class] if runtime.use_rxn_class else None,
        raw_infos=[raw_info],
    )
    loader = DataLoader(
        dataset,
        collate_fn=runtime.collate_fn,
        shuffle=False,
        batch_size=1,
        num_workers=args.num_workers,
    )

    batch = next(iter(loader))
    answers, _ = run_beam_decode(runtime, batch, args)

    if len(answers) != args.aug_time:
        raise RuntimeError(
            "Unexpected answer group size: "
            f"{len(answers)} vs aug_time={args.aug_time}"
        )
    merged = rerank_predictions(
        answers,
        aug_time=args.aug_time,
        canonicalize=not args.org_output,
        score_alpha=args.score_alpha,
    )
    result = {
        "args": vars(args),
        "product_smiles": args.product_smiles,
        "rxn_class": rxn_class,
        "prediction": merged,
        "raw_prediction_group": answers,
    }

    print("[RESULT]")
    print(json.dumps(result, indent=4))
    if args.output_json:
        with open(args.output_json, "w") as fout:
            json.dump(result, fout, indent=4)


if __name__ == "__main__":
    main()
