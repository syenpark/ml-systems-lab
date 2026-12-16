"""DataLoader at scale on GPU: does the GPU wait for data? workers / pin_memory / non_blocking / prefetch_factor.

Each sample costs --sample-ms of CPU-side "decode" time (sleep) and is an image-sized tensor (3×224×224 float),
so a batch of 64 is ~38 MB that must cross PCIe.

Run on a GPU machine, from the repo root:
    torchrun --nproc-per-node=2 -m training.ddp_gpu.g2_dataloader --workers 0
    torchrun --nproc-per-node=2 -m training.ddp_gpu.g2_dataloader --workers 4
    torchrun --nproc-per-node=2 -m training.ddp_gpu.g2_dataloader --workers 4 --pin-memory --non-blocking
Local CPU dry run (gloo):
    uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
        -m training.ddp_gpu.g2_dataloader --workers 2 --batch 8 --steps 10
Prints one JSON line (rank 0): data_wait_ms = time blocked in next(loader); step_ms = whole iteration.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler


class SlowImages(Dataset):
    """Fake image dataset: every __getitem__ 'decodes' for sample_ms, then returns a 3×224×224 tensor."""

    def __init__(self, n: int, sample_ms: float) -> None:
        self.n, self.sample_ms = n, sample_ms
        self.base = torch.randn(3, 224, 224)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        if self.sample_ms:
            time.sleep(self.sample_ms / 1000)  # stands in for read + decode + augment on the CPU
        return self.base.clone(), i % 10


def make_model(hidden: int, layers: int) -> nn.Sequential:
    mods: list[nn.Module] = [nn.Conv2d(3, 64, 7, stride=2, padding=3), nn.ReLU(),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, hidden), nn.ReLU()]
    for _ in range(layers):
        mods += [nn.Linear(hidden, hidden), nn.ReLU()]
    return nn.Sequential(*mods, nn.Linear(hidden, 10))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=0, help="DataLoader num_workers (0 = main process)")
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--non-blocking", action="store_true", help=".to(dev, non_blocking=True); async only with pinned memory")
    p.add_argument("--prefetch-factor", type=int, default=2, help="batches queued per worker (workers > 0 only)")
    p.add_argument("--sample-ms", type=float, default=0.5, help="CPU cost per sample")
    p.add_argument("--batch", type=int, default=64, help="per rank")
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--warmup", type=int, default=5)
    args = p.parse_args()

    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device(f"cuda:{local}") if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(dev)
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    total = (args.steps + args.warmup) * args.batch * world
    ds = SlowImages(total, args.sample_ms)
    sampler = DistributedSampler(ds, shuffle=True, seed=0)
    extra = {"prefetch_factor": args.prefetch_factor, "persistent_workers": True} if args.workers > 0 else {}
    loader = DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                        pin_memory=args.pin_memory and cuda, drop_last=True, **extra)

    torch.manual_seed(0)
    ddp = DistributedDataParallel(make_model(args.hidden, args.layers).to(dev), device_ids=[local] if cuda else None)
    opt = torch.optim.SGD(ddp.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    sampler.set_epoch(0)
    it = iter(loader)  # workers start at the first next()
    waits, steps = [], []
    for k in range(args.warmup + args.steps):
        t0 = time.perf_counter()
        xb, yb = next(it)  # blocks here if no batch is ready = data wait
        t1 = time.perf_counter()
        xb = xb.to(dev, non_blocking=args.non_blocking)  # PCIe copy
        yb = yb.to(dev, non_blocking=args.non_blocking)
        loss = loss_fn(ddp(xb), yb)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sync()  # wait for the GPU before reading the clock
        t2 = time.perf_counter()
        if k >= args.warmup:
            waits.append((t1 - t0) * 1000)
            steps.append((t2 - t0) * 1000)

    if rank == 0:
        w, s = statistics.median(waits), statistics.median(steps)
        print(json.dumps({"world": world, "device": torch.cuda.get_device_name(dev) if cuda else "cpu",
                          "cpus": os.cpu_count(), "workers": args.workers, "pin_memory": args.pin_memory,
                          "non_blocking": args.non_blocking, "prefetch_factor": args.prefetch_factor if args.workers else None,
                          "batch_per_rank": args.batch, "batch_prep_ms_est": round(args.batch * args.sample_ms, 1),
                          "data_wait_ms": round(w, 2), "step_ms_median": round(s, 2),
                          "data_wait_pct": round(100 * w / s, 1),
                          "samples_per_s": round(world * args.batch / (s / 1000), 1)}))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
