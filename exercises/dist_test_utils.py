"""
Shared utilities for running multi-process torch.distributed tests on CPU with gloo backend.

Provides a reusable harness for spawning worker processes, initializing process groups,
and collecting results via mp.Manager().dict().
"""

from __future__ import annotations

import contextlib
import os
import random
import typing

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _get_mp_context() -> mp.context.BaseContext:
    """Return a multiprocessing context that works with autograd.

    Uses 'spawn' to avoid 'fork' + autograd threading conflicts on macOS.
    """
    return mp.get_context("spawn")


def setup_dist(rank: int, world_size: int, port: int) -> None:
    """Initialize the gloo process group for a single worker."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def teardown_dist() -> None:
    """Destroy the current process group."""
    dist.destroy_process_group()


def run_workers(
    worker_fn: typing.Callable[..., None],
    world_size: int,
    **kwargs: typing.Any,
) -> dict[int, typing.Any]:
    """Spawn *world_size* worker processes and collect their results.

    Each worker receives ``(rank, world_size, port, results, **kwargs)``
    where *results* is a ``mp.Manager().dict()`` that workers write into.

    Returns the results dict (keyed by rank) after all workers join.
    Raises RuntimeError if any worker exits with a non-zero code.
    """
    ctx = _get_mp_context()
    manager = mp.Manager()
    results = manager.dict()
    port = random.randint(29500, 29999)

    processes: list[mp.Process] = []
    for rank in range(world_size):
        p = ctx.Process(
            target=worker_fn,
            args=(rank, world_size, port, results),
            kwargs=kwargs,
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    failed = [i for i, p in enumerate(processes) if p.exitcode != 0]
    if failed:
        manager.shutdown()
        raise RuntimeError(f"Workers {failed} failed")

    # Copy results before shutting down manager
    out = dict(results)
    manager.shutdown()
    return out
