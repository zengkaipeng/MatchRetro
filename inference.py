import argparse
import os

from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.Dataset import InferenceDataset2D
from utils.data_utils import load_inference_data
from utils.inference_runtime import (
    add_beam_arguments,
    add_generation_arguments,
    add_model_bundle_arguments,
    is_cuda_oom_error,
    load_inference_runtime,
    resolve_inference_arguments,
    run_beam_decode,
    write_oom_batch_context,
)
from utils.prediction_io import IncrementalPredictionWriter
from utils.rerank import rerank_predictions


def build_parser():
    parser = argparse.ArgumentParser(
        "Batch beam-search inference for MatchRetro and the UAlign baseline"
    )
    add_model_bundle_arguments(parser)
    parser.add_argument(
        "--data_path",
        required=True,
        type=str,
        help="csv path containing inference reactions",
    )
    add_generation_arguments(parser, num_workers_default=4)
    parser.add_argument(
        "--bs", type=int, default=32, help="batch size for inference"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="folder for output json"
    )
    parser.add_argument(
        "--start_id",
        default=1,
        type=int,
        help="start row id (1-based, inclusive)",
    )
    parser.add_argument(
        "--end_id",
        default=-1,
        type=int,
        help="end row id (1-based, inclusive), negative means all",
    )
    add_beam_arguments(parser)
    parser.add_argument(
        "--write_every",
        type=int,
        default=1000,
        help="flush interval for saving intermediate results",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    resolve_inference_arguments(parser, args)
    if args.write_every <= 0:
        parser.error("--write_every must be positive")
    print(args)

    runtime = load_inference_runtime(args)
    print("[INFO] padding index", runtime.tokenizer.token2idx["<PAD>"])
    print("[INFO] end_idx", runtime.tokenizer.token2idx["<END>"])

    prods, clas, rxns, si, ei = load_inference_data(
        args.data_path,
        verbose=True,
        start_id=args.start_id,
        end_id=args.end_id,
        return_range=True,
        require_class=runtime.use_rxn_class,
        num_class=runtime.model_arch.get("n_class"),
    )
    dataset = InferenceDataset2D(
        products=prods,
        raw_infos=rxns,
        aug_time=args.aug_time,
        rxn_class=clas if runtime.use_rxn_class else None,
    )
    loader = DataLoader(
        dataset,
        collate_fn=runtime.collate_fn,
        shuffle=False,
        batch_size=args.bs,
        num_workers=args.num_workers,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    output_stem = f"{si}-{ei}"
    out_name = os.path.join(args.output_dir, f"{output_stem}.json")
    writer = IncrementalPredictionWriter(
        out_name, args=args, write_every=args.write_every
    )

    for batch_id, batch in enumerate(tqdm(loader)):
        raw_infos = []
        try:
            answers, raw_infos = run_beam_decode(runtime, batch, args)
        except Exception as exc:
            if not is_cuda_oom_error(exc):
                raise
            fail_path, fail_products = write_oom_batch_context(
                args.output_dir,
                output_stem,
                batch_id,
                raw_infos,
                args,
            )
            print(
                "[FATAL] CUDA OOM remains after KV-cache fallback. "
                f"Batch raw info written to {fail_path}"
            )
            print("[FATAL] Product list for manual verification:")
            for product in fail_products:
                print(product)
            raise SystemExit(1) from exc

        if len(answers) % args.aug_time != 0:
            raise RuntimeError(
                "Beam answer count is not divisible by aug_time: "
                f"{len(answers)} vs {args.aug_time}"
            )
        for offset in range(0, len(answers), args.aug_time):
            raw_index = offset // args.aug_time
            predictions = rerank_predictions(
                answers[offset: offset + args.aug_time],
                aug_time=args.aug_time,
                canonicalize=True,
                score_alpha=args.score_alpha,
            )
            raw_info = raw_infos[raw_index]
            writer.extend([{
                "query": raw_info["reactants>reagents>production"],
                "idx": raw_info["id"],
                "rxn_class": raw_info.get("class"),
                "prediction": predictions,
                "answer": raw_info["answer"],
            }])

    writer.finalize()


if __name__ == "__main__":
    main()
