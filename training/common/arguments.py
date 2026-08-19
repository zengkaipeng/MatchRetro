from .evaluation import add_greedy_eval_arguments
from utils.data_utils import parse_num_class


def add_common_training_arguments(parser, *, seed, distributed):
    parser.add_argument("--seed", type=int, default=seed, help="random seed")
    parser.add_argument(
        "--bs",
        type=int,
        default=512,
        help="batch size per process" if distributed else "batch size",
    )
    parser.add_argument("--epoch", type=int, default=200, help="max epoch")
    parser.add_argument(
        "--early_stop",
        default=10,
        type=int,
        help="early-stop window (effective when >=5)",
    )
    if not distributed:
        parser.add_argument(
            "--device", default=-1, type=int, help="cuda device id"
        )
    parser.add_argument("--lr", default=1e-3, type=float, help="learning rate")


def add_tokenizer_checkpoint_arguments(parser, *, strict_load):
    parser.add_argument(
        "--token_path",
        type=str,
        default="",
        help="json token file path (used when not loading tokenizer checkpoint)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="model checkpoint path to resume from",
    )
    if strict_load:
        parser.add_argument(
            "--strict_load",
            action="store_true",
            help="load checkpoint with strict=True (default: strict=False)",
        )
    parser.add_argument(
        "--token_ckpt",
        type=str,
        default="",
        help="tokenizer checkpoint path (required with --checkpoint)",
    )


def add_scheduler_arguments(parser):
    parser.add_argument(
        "--lrgamma",
        type=float,
        default=1,
        help="gamma for ExponentialLR scheduler",
    )
    parser.add_argument("--warmup", type=int, default=4, help="warmup epochs")
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="gradient accumulation steps (disabled during warmup epochs)",
    )
    parser.add_argument(
        "--kill_protect",
        type=int,
        default=0,
        help="minimum epoch index to enable early-stop checking",
    )


def add_output_arguments(parser, *, base_log):
    parser.add_argument(
        "--base_log",
        default=base_log,
        type=str,
        help="base directory for logs/checkpoints",
    )
    parser.add_argument(
        "--log_name",
        type=str,
        default="",
        help="custom log folder name (defaults to timestamp)",
    )


def add_execution_arguments(parser, *, distributed):
    worker_name = "--num_workers" if distributed else "--num_worker"
    parser.add_argument(worker_name, type=int, default=0, help="dataloader workers")
    if not distributed:
        return
    parser.add_argument(
        "--port",
        type=int,
        default=12345,
        help="DDP init tcp port (overridden by torchrun env)",
    )
    parser.add_argument(
        "--silence",
        action="store_true",
        help="disable tqdm progress bars while keeping epoch/final summaries",
    )
    parser.add_argument("--local_rank", "--local-rank", default=-1, type=int)


def add_stage1_arguments(
    parser, *, model_name, base_log, distributed, matchretro
):
    parser.add_argument(
        "--train_data_path",
        required=True,
        type=str,
        help="single csv file path containing training reactions",
    )
    parser.add_argument(
        "--valid_data_path",
        required=True,
        type=str,
        help="json path containing validation smiles",
    )
    parser.add_argument(
        "--model_arch_path",
        required=True,
        type=str,
        help=f"json path containing {model_name} architecture config",
    )
    add_common_training_arguments(
        parser, seed=2025 if distributed else 2023, distributed=distributed
    )
    if matchretro:
        parser.add_argument(
            "--weight_match",
            type=float,
            default=1.0,
            help="weight for match loss in stage-I (AE) training",
        )
    add_output_arguments(parser, base_log=base_log)
    add_tokenizer_checkpoint_arguments(parser, strict_load=False)
    parser.add_argument(
        "--num_class",
        type=parse_num_class,
        default=0,
        help=(
            "number of reaction classes; use 0 for class-unknown mode. "
            "Stage I uses this to prepare the tokenizer, while Stage II "
            "uses it to activate class conditioning"
        ),
    )
    add_scheduler_arguments(parser)
    add_execution_arguments(parser, distributed=distributed)
    return parser


def add_stage2_arguments(
    parser, *, model_name, base_log, distributed, matchretro
):
    parser.add_argument(
        "--data_path",
        required=True,
        type=str,
        help="directory containing canonicalized_raw_{train,val,test}.csv",
    )
    parser.add_argument(
        "--model_arch_path",
        required=True,
        type=str,
        help=f"json path containing {model_name} architecture config",
    )
    add_common_training_arguments(parser, seed=2025, distributed=distributed)
    parser.add_argument(
        "--num_class",
        type=parse_num_class,
        default=0,
        help=(
            "number of reaction classes; use 0 for class-unknown mode. "
            "Stage I uses this to prepare the tokenizer, while Stage II "
            "uses it to activate class conditioning"
        ),
    )
    parser.add_argument(
        "--smiles_aug_prob",
        type=float,
        default=1.0,
        help="smiles randomization probability for train split",
    )
    if matchretro:
        parser.add_argument(
            "--cls_weight", type=float, default=1.0,
            help="weight for cls loss",
        )
        parser.add_argument(
            "--match_weight", type=float, default=1.0,
            help="weight for match loss",
        )
    add_output_arguments(parser, base_log=base_log)
    add_tokenizer_checkpoint_arguments(parser, strict_load=True)
    add_scheduler_arguments(parser)
    add_execution_arguments(parser, distributed=distributed)
    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="evaluate/save with EMA weights during Stage-II training",
    )
    parser.add_argument(
        "--ema_config",
        type=str,
        default="",
        help="json file containing EMA config",
    )
    add_greedy_eval_arguments(parser)
    return parser
