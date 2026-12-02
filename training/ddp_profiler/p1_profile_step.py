"""Profile a few DDP training steps on CPU and export a timeline (Chrome trace).

Run (CPU / gloo, MacBook OK), from the repo root:
    uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
        -m training.ddp_profiler.p1_profile_step
    # make data loading slow (30 ms per batch), first with no workers, then with 2:
    ... -m training.ddp_profiler.p1_profile_step --slow-data-ms 30 --workers 0
    ... -m training.ddp_profiler.p1_profile_step --slow-data-ms 30 --workers 2
Then open traces/rank0*.json in https://ui.perfetto.dev (drag and drop).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.profiler import ProfilerActivity
from torch.profiler import profile
from torch.profiler import record_function
from torch.profiler import schedule
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

from py.utils.custom_logging import SetLogger
from training.ddp_buckets.c1_ddp_buckets import make_model

logger = SetLogger().logger

STEPS = 5  # 1 wait + 1 warmup + 3 recorded
BATCH = 64
BLOCKS = ("1_data", "2_forward", "3_backward", "4_optimizer")


class SlowDataset(Dataset):
    """One sample = 1024 random numbers; sleeps so a whole batch costs `batch_ms`."""

    def __init__(self, batch_ms: float) -> None:
        self.per_sample = batch_ms / 1000 / BATCH

    def __len__(self) -> int:
        return BATCH * 100

    def __getitem__(self, i: int) -> torch.Tensor:
        time.sleep(self.per_sample)  # stands in for reading + decoding from disk
        return torch.randn(1024)


def main() -> None:
    """Run STEPS DDP steps under torch.profiler and save one trace per rank."""
    p = argparse.ArgumentParser()
    p.add_argument("--slow-data-ms", type=float, default=0.0, help="0 = in-memory randn")
    p.add_argument("--workers", type=int, default=0, help="DataLoader num_workers")
    args = p.parse_args()

    dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.manual_seed(0)
    ddp = DistributedDataParallel(make_model())
    opt = torch.optim.SGD(ddp.parameters(), lr=0.01)
    out = Path("traces")
    out.mkdir(exist_ok=True)
    tag = f"_data{int(args.slow_data_ms)}ms_w{args.workers}" if args.slow_data_ms else ""

    batches = None
    if args.slow_data_ms:
        loader = DataLoader(SlowDataset(args.slow_data_ms), batch_size=BATCH, num_workers=args.workers)
        batches = iter(loader)

    def save(prof) -> None:
        prof.export_chrome_trace(str(out / f"rank{rank}{tag}.json"))

    with profile(
        activities=[ProfilerActivity.CPU],  # on a GPU machine add ProfilerActivity.CUDA
        schedule=schedule(wait=1, warmup=1, active=3),
        on_trace_ready=save,
    ) as prof:
        for _ in range(STEPS):
            with record_function("1_data"):
                x = next(batches) if batches else torch.randn(BATCH, 1024)
            with record_function("2_forward"):
                loss = ddp(x).pow(2).mean()
            with record_function("3_backward"):
                loss.backward()  # DDP's hooks + gloo all-reduce run inside
            with record_function("4_optimizer"):
                opt.step()
                opt.zero_grad(set_to_none=True)
            prof.step()  # tell the profiler one step is done

    if rank == 0:
        avg = {e.key: e.cpu_time_total / e.count / 1000 for e in prof.key_averages() if e.key in BLOCKS}
        logger.info("per step (ms): %s", "  ".join(f"{k}={avg.get(k, 0):.1f}" for k in BLOCKS))
        logger.info("trace saved: %s/rank0%s.json", out, tag)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
