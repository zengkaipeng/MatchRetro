import argparse
import json
import os

from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.Dataset import InferenceDataset2D
from utils.data_utils import load_inference_data
from utils.inference_runtime import (
    add_generation_arguments,
    add_model_bundle_arguments,
    is_cuda_oom_error,
    load_inference_runtime,
    resolve_inference_arguments,
    write_oom_batch_context,
)
from utils.inference_tools import (
    greedy_inference_expalign,
    greedy_inference_ualign,
)


def _format_output_records(answers, raw_infos):
    if len(answers) != len(raw_infos):
        raise RuntimeError(
            "Greedy answer count does not match input count: "
            f"{len(answers)} vs {len(raw_infos)}"
        )
    return [
        {
            "query": info["reactants>reagents>production"],
            "idx": info["id"],
            "rxn_class": info.get("class"),
            "prediction": {"answer": answer},
            "answer": info["answer"],
        }
        for answer, info in zip(answers, raw_infos)
    ]


def build_parser():
    parser = argparse.ArgumentParser(
        "Greedy inference for MatchRetro and the UAlign baseline"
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
        aug_time=1,
        rxn_class=clas if runtime.use_rxn_class else None,
    )
    loader = DataLoader(
        dataset,
        collate_fn=runtime.collate_fn,
        shuffle=False,
        batch_size=args.bs,
        num_workers=args.num_workers,
    )

    out_infos, write_counter = [], 0
    os.makedirs(args.output_dir, exist_ok=True)
    output_stem = f"{si}-{ei}"
    out_name = os.path.join(args.output_dir, f"{output_stem}.json")

    for batch_id, batch in enumerate(tqdm(loader)):
        raw_infos = []
        try:
            if args.model_type == "matchretro":
                data, start_tokens, atom_symbols, raw_infos = batch
                answers = greedy_inference_expalign(
                    model=runtime.model,
                    prod=data,
                    start_tokens=start_tokens,
                    atom_symbols=atom_symbols,
                    device=runtime.device,
                    tokenizer=runtime.tokenizer,
                    max_len=args.max_len,
                    end_token="<END>",
                    pad_token="<PAD>",
                    use_kv_cache=not args.disable_kv_cache,
                )
            else:
                data, start_tokens, raw_infos = batch
                answers = greedy_inference_ualign(
                    model=runtime.model,
                    prod=data,
                    start_tokens=start_tokens,
                    device=runtime.device,
                    tokenizer=runtime.tokenizer,
                    max_len=args.max_len,
                    end_token="<END>",
                    pad_token="<PAD>",
                    use_kv_cache=not args.disable_kv_cache,
                )
        except Exception as exc:
            if not is_cuda_oom_error(exc):
                raise
            fail_path, _ = write_oom_batch_context(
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
            raise SystemExit(1) from exc

        batch_records = _format_output_records(answers, raw_infos)
        out_infos.extend(batch_records)
        write_counter += len(batch_records)
        if write_counter >= args.write_every:
            write_counter %= args.write_every
            with open(out_name, "w") as fout:
                json.dump({"args": vars(args), "answer": out_infos}, fout, indent=4)

    with open(out_name, "w") as fout:
        json.dump({"args": vars(args), "answer": out_infos}, fout, indent=4)


if __name__ == "__main__":
    main()
