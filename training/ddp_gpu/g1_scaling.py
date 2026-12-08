"""1 GPU vs 2 GPUs: DDP scaling efficiency with NCCL (falls back to CPU + gloo for a dry run).

Run on a 2-GPU machine, from the repo root:
    uv run torchrun --nproc-per-node=1 -m training.ddp_gpu.g1_scaling
    uv run torchrun --nproc-per-node=2 -m training.ddp_gpu.g1_scaling
    uv run torchrun --nproc-per-node=2 -m training.ddp_gpu.g1_scaling --profile   # trace with CUDA kernels
Scaling efficiency = throughput(2 GPUs) / (2 × throughput(1 GPU)).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.profiler import ProfilerActivity, profile, record_function, schedule


def make_model(hidden: int, layers: int) -> nn.Sequential:
    """Stack of Linear + ReLU; gradient size per layer = hidden² × 4 bytes."""
    mods: list[nn.Module] = []
    for _ in range(layers):
        mods += [nn.Linear(hidden, hidden), nn.ReLU()]
    return nn.Sequential(*mods)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--batch", type=int, default=64, help="per GPU (same on 1 and 2 GPUs)")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--bucket-cap-mb", type=float, default=25.0)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()

    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device(f"cuda:{local}") if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(dev)
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    torch.manual_seed(0)
    ddp = DistributedDataParallel(make_model(args.hidden, args.layers).to(dev),
                                  device_ids=[local] if cuda else None, bucket_cap_mb=args.bucket_cap_mb)
    opt = torch.optim.SGD(ddp.parameters(), lr=1e-3)
    x = torch.randn(args.batch, args.hidden, device=dev)  # data already on the device: we measure compute + comm only

    def step() -> None:
        with record_function("forward"):
            loss = ddp(x).pow(2).mean()
        with record_function("backward"):
            loss.backward()  # NCCL all-reduce of the buckets overlaps this
        with record_function("optimizer"):
            opt.step()
            opt.zero_grad(set_to_none=True)

    for _ in range(args.warmup):
        step()
    sync()

    times = []
    for _ in range(args.steps):
        t0 = time.perf_counter()
        step()
        sync()  # GPU work is async: wait for it before reading the clock
        times.append((time.perf_counter() - t0) * 1000)

    if args.profile:
        out = Path("traces")
        out.mkdir(exist_ok=True)
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
        with profile(activities=acts, schedule=schedule(wait=1, warmup=1, active=3),
                     on_trace_ready=lambda pr: pr.export_chrome_trace(str(out / f"g1_w{world}_rank{rank}.json"))) as prof:
            for _ in range(5):
                step()
                prof.step()

    med = statistics.median(times)
    if rank == 0:
        grads_mb = args.layers * (args.hidden * args.hidden + args.hidden) * 4 / 2**20
        print(json.dumps({"world": world, "device": torch.cuda.get_device_name(dev) if cuda else "cpu",
                          "batch_per_rank": args.batch, "grads_MiB": round(grads_mb, 1),
                          "step_ms_median": round(med, 2),
                          "samples_per_s": round(world * args.batch / (med / 1000), 1)}))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
