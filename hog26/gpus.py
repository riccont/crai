"""One training on several GPUs: torchrun starts one program for each, and they agree through this. With one GPU it does nothing."""
from __future__ import annotations

import os
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist

RANK, WORLD = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
FIRST = RANK == 0                                      # the one that writes the files


def share(x: torch.Tensor, call, *how) -> torch.Tensor:
    y = x.cpu() if os.name == "nt" else x              # Windows cannot send what is on the GPU
    call(y, *how)
    return y.to(x.device)


def begin() -> None:
    if WORLD > 1:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)) % torch.cuda.device_count())
        dist.init_process_group("gloo" if os.name == "nt" else "nccl", timeout=timedelta(hours=3))


def end() -> None:
    if WORLD > 1:
        dist.barrier()
        dist.destroy_process_group()


def wait() -> None:
    if WORLD > 1:
        dist.barrier()


def total(*x, how: str = "SUM") -> np.ndarray:
    """These numbers over all the GPUs."""
    x = np.array(x, np.float64)
    if WORLD > 1:
        x = share(torch.from_numpy(x).cuda(), dist.all_reduce, getattr(dist.ReduceOp, how)).cpu().numpy()
    return x


def gather(x: list) -> list:
    every = [x]
    if WORLD > 1:
        every = [None] * WORLD
        dist.all_gather_object(every, x)
    return [y for z in every for y in z]


@torch.no_grad()
def add_gradients(params: list) -> None:
    """The sum of the GPUs' gradients, on all of them. A parameter that only one of them used still counts."""
    if WORLD == 1:
        return
    has = total(*[p.grad is not None for p in params], how="MAX")
    params = [p for p, h in zip(params, has) if h]
    flat = share(torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten() for p in params]), dist.all_reduce)
    for p, g in zip(params, flat.split([p.numel() for p in params])):
        p.grad = g.view_as(p).clone()


@torch.no_grad()
def same(params: list) -> None:
    """The first GPU's weights on all of them."""
    if WORLD > 1:
        flat = share(torch.cat([p.flatten() for p in params]), dist.broadcast, 0)
        for p, x in zip(params, flat.split([p.numel() for p in params])):
            p.copy_(x.view_as(p))
