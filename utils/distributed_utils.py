import os
import time

import torch
import torch.distributed as torch_dist


def init_distributed_from_env(args):
    if not torch.cuda.is_available():
        raise RuntimeError("DDP training requires CUDA devices")

    required_env = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    missing = [name for name in required_env if name not in os.environ]
    if missing:
        raise RuntimeError(
            "torchrun environment variables are required for DDP: "
            + ", ".join(missing)
        )

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))

    args.rank = rank
    args.world_size = world_size
    args.local_rank = local_rank
    args.local_world_size = local_world_size
    args.num_gpus = world_size
    if hasattr(args, "port"):
        args.port = int(os.environ.get("MASTER_PORT", args.port))

    torch.cuda.set_device(local_rank)
    torch_dist.init_process_group(backend="nccl", init_method="env://")
    return torch.device(f"cuda:{local_rank}"), rank == 0


def resolve_shared_run_name(log_name):
    if log_name:
        return log_name
    if not torch_dist.is_available() or not torch_dist.is_initialized():
        return str(time.time())

    shared_name = [str(time.time()) if torch_dist.get_rank() == 0 else None]
    torch_dist.broadcast_object_list(shared_name, src=0)
    return shared_name[0]


def cleanup_distributed():
    if not torch_dist.is_available() or not torch_dist.is_initialized():
        return
    torch_dist.destroy_process_group()
