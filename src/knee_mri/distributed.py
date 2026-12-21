"""Single-node multi-GPU plumbing (DDP over ``torchrun``).

Only rank 0 logs, checkpoints and evaluates; the other ranks hold the barrier
so the process group stays in lockstep. That keeps the single-GPU code path and
the DDP path identical apart from the sampler and the wrapper.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool = False
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    device: torch.device | None = None

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def world_size_from_env() -> int:
    return int(os.environ.get("WORLD_SIZE", "1") or 1)


def init_distributed(enabled: bool, device: torch.device) -> DistributedContext:
    """Initialise a process group when ``torchrun`` launched more than one rank."""
    if not enabled:
        return DistributedContext()
    if world_size_from_env() <= 1:
        raise RuntimeError(
            "--distributed needs torchrun, e.g. "
            "torchrun --nproc_per_node=2 -m knee_mri train --config configs/gpu.yaml --distributed"
        )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    backend = "nccl" if device.type == "cuda" else "gloo"
    dist.init_process_group(backend=backend)
    return DistributedContext(
        enabled=True,
        rank=dist.get_rank(),
        world_size=dist.get_world_size(),
        local_rank=local_rank,
        device=device,
    )


def barrier(context: DistributedContext) -> None:
    if context.enabled:
        dist.barrier()


def broadcast_bool(value: bool, context: DistributedContext) -> bool:
    """Share rank-0's decision (early stopping, for instance) with everyone."""
    if not context.enabled:
        return value
    payload = [bool(value)]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


def cleanup(context: DistributedContext) -> None:
    if context.enabled and dist.is_initialized():
        dist.destroy_process_group()
