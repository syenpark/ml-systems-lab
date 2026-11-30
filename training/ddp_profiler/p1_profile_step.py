"""Profile a few DDP training steps on CPU and export a timeline (Chrome trace).

Run (CPU / gloo, MacBook OK), from the repo root:
    uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
        -m training.ddp_profiler.p1_profile_step
Then open traces/rank0.json in https://ui.perfetto.dev (drag and drop).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.profiler import ProfilerActivity
from torch.profiler import profile
from torch.profiler import record_function
from torch.profiler import schedule

from py.utils.custom_logging import SetLogger
from training.ddp_buckets.c1_ddp_buckets import make_model

logger = SetLogger().logger

STEPS = 5  # 1 wait + 1 warmup + 3 recorded


def main() -> None:
    """Run STEPS DDP steps under torch.profiler and save one trace per rank."""
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.manual_seed(0)
    ddp = DistributedDataParallel(make_model())
    opt = torch.optim.SGD(ddp.parameters(), lr=0.01)
    out = Path("traces")
    out.mkdir(exist_ok=True)

    def save(prof) -> None:
        prof.export_chrome_trace(str(out / f"rank{rank}.json"))

    with profile(
        activities=[ProfilerActivity.CPU],  # on a GPU machine add ProfilerActivity.CUDA
        schedule=schedule(wait=1, warmup=1, active=3),
        on_trace_ready=save,
    ) as prof:
        for _ in range(STEPS):
            with record_function("1_data"):
                x = torch.randn(64, 1024)
            with record_function("2_forward"):
                loss = ddp(x).pow(2).mean()
            with record_function("3_backward"):
                loss.backward()  # DDP's hooks + gloo all-reduce run inside
            with record_function("4_optimizer"):
                opt.step()
                opt.zero_grad(set_to_none=True)
            prof.step()  # tell the profiler one step is done

    if rank == 0:
        table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=8)
        logger.info("\n%s", table)
        logger.info("trace saved: %s/rank0.json", out)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
