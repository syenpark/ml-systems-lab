# Training Lab

PyTorch distributed-training and GPU timing experiments.

## How to Run

```text
macOS (host):   uv run torchrun --nproc-per-node=N --master_addr=127.0.0.1 \
                  --master_port=29500 -m training.<module>

Podman (Linux): podman run --rm -it ghcr.io/syenpark/pytorch-ddp:latest \
                  torchrun --standalone --nproc-per-node=N -m training.<module>
```

```text
training/
├── dataloader_benchmark.py            DistributedSampler on/off + DDP smoke test
├── dataloader_benchmark_straggler.py  one slow rank vs DDP gradient sync
├── gpu_inference_timing.py            naive vs synchronized GPU timing (MPS)
├── gpu_inference_profiling.py         torch.profiler / MPS trace (CUDA or MPS)
├── ddp_buckets/                       bucket / ring-allreduce / FSDP micro-examples
├── ddp_checkpoint/                    crash mid-run → resume → same weights
├── ddp_profiler/                      torch.profiler trace of one DDP step (CPU)
├── ddp_gpu/                           1 vs 2 GPU scaling efficiency (NCCL)
└── Containerfile                      image used by the torchrun examples above
```

## Part 0 — Core Concepts

### What do weights, loss, gradients, and optimizer each do?

*What is the one training step actually doing?*

```bash
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.ddp_buckets.c1_ddp_buckets
```

```text
one step, same on every rank:

  x ──forward(weights)──▶ y ──▶ loss = one number (how far y is from target)
                               │
  weights ──gradient───────────┘   backward(): d(loss)/d(each weight),
        │                           stored in weight.grad (NOT a new weights)
        ▼
  optimizer.step():   weight -= lr × gradient     (Adam etc.)
  optimizer.zero_grad()

weights = the memory of the model
loss    = a score, computed by forward, never used to update anything itself
gradient= the "which way to nudge", computed by backward
optimizer= the only thing that actually moves the weights
```

```text
autograd  → COMPUTES gradients inside backward()  (always — even on 1 GPU; += into .grad)
DDP       → a wrapper that hooks into autograd → AVERAGES grads across ranks (only when distributed)
optimizer → only UPDATES weights from .grad in step()  (never computes gradients)
```

autograd is PyTorch's built-in engine; DDP rides on it via hooks (see next section).

- the optimizer never sees loss or forward — it consumes `.grad` and updates
  weights. That's why all DDP needs to average is the gradients.
- `zero_grad` matters: `.grad` accumulates across steps, so skipping it adds
  old gradients into the next update.

### What are DDP hooks and buckets?

*Why does DDP start all-reduce in the middle of `backward()` instead of
waiting until it finishes?*

```bash
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.ddp_buckets.c1_ddp_buckets --bucket-cap-mb 1    # many small buckets
```

What you see: the comm hook fires several times inside one `loss.backward()`
call, each firing = one bucket's all-reduce starting.

```text
backward() fills gradients last-layer-first:

  grad L8 ─▶ grad L7 ─▶ grad L6 ─▶ ... ─▶ grad L1
       │              │
       └─ bucket (~25 MB of grads) fills up → HOOK fires right there
          → all-reduce(that bucket) starts on a background stream
          → rest of backward keeps computing
```

- **hook** = a callback DDP attaches to leaf params: "your grad is filled,
  you can ship now". It fires inside `backward()`, once per ready bucket.
- **bucket** = a group of params whose grads are all-reduced together (default
  25 MB). One all-reduce per bucket, not per param — batching cuts per-message
  overhead.
- because each bucket ships as soon as it's ready, communication overlaps the
  remaining backward — comm is mostly hidden. c3's cost model shows when it
  stops being hidden.

### Bucket size: when does all-reduce start? (`bucket_cap_mb`)

*Does `bucket_cap_mb` change the amount of compute, or when communication happens?*

```bash
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.ddp_buckets.c1_ddp_buckets --bucket-cap-mb 1     # also try 25 (default), 100
```

<details><summary>zsh shortcut (alias, since <code>$B</code> doesn't word-split in zsh)</summary>

```bash
alias B='uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 -m training.ddp_buckets.c1_ddp_buckets'
B --bucket-cap-mb 1
B --bucket-cap-mb 25     # default
B --bucket-cap-mb 100
```

</details>

Model: 8 × `Linear(1024, 1024)` → ~4 MB of grads per layer, ~34 MB total (CPU, gloo, 2 ranks).

What you see: cap 1 → 8 all-reduce calls (one layer each; a layer is never
split), cap 25 → 2 calls (7 layers, then the first layer alone), cap 100 → 1
call. Bucket 0 always holds the *last* layers. Smaller caps start the first
all-reduce earlier (cap 1: right after backward begins). Backward time is about
the same for all three, and the weight checksum is identical.

```text
backward order:  L8 → L7 → … → L1

cap 1:    [L8][L7][L6][L5][L4][L3][L2][L1]   8 sends, first one starts early
cap 25:   [L8 … L2      ][L1]                 2 sends
cap 100:  [L8 … L1           ]                1 send, starts only at the end

a bucket closes once its size reaches the cap (so it can overshoot the cap a bit);
it's "ready" when every gradient assigned to it has arrived → hook → all-reduce
```

- Bucket size changes **when** communication starts and in how many pieces —
  not the math (same checksum) and not the gradient compute time.
- `backward()` returns only after every bucket's all-reduce is done, so what
  changes is the exposed comm wait at the end of backward. Too big → no
  overlap; too small → per-call overhead.

<details><summary>Why CPU shows no speedup</summary>

On CPU (gloo), compute and communication share the same cores, so overlap gains
little. The real difference should show on GPU + NCCL (separate compute and comm
streams) — see [Part 5](#part-5--ddp-on-gpus-scaling-efficiency).

</details>

## Part 1 — How DDP Works

### Who does what

*Which component splits the data, and which one syncs the model?*

```text
torchrun --nproc-per-node=2        (spawns ranks + sets env, then just watches)
   ├───────────────────────────────┐
   ▼                               ▼
rank 0                           rank 1
┌─ DataLoader ────────────┐      ┌─ DataLoader ────────────┐
│ sampler  → [0, 2, 4, …] │      │ sampler  → [1, 3, 5, …] │  ← split by math, no comm
│ dataset[i] → 1 sample   │      │ dataset[i] → 1 sample   │
│ collate ×B → batch      │      │ collate ×B → batch      │
└───────────┬─────────────┘      └───────────┬─────────────┘
            ▼                                ▼
   DDP(model) fwd + bwd             DDP(model) fwd + bwd
            │ ◀──── AllReduce(grad) ────▶    │               ← the only comm per step
            ▼                                ▼
     optimizer.step()                 optimizer.step()       → identical weights
```

| Component | Job | In `dataloader_benchmark.py` |
| --- | --- | --- |
| torchrun | launcher: spawns N copies, sets `RANK` / `WORLD_SIZE` / `MASTER_ADDR` / `MASTER_PORT` | `--nproc-per-node=2` |
| DataLoader | drives the loop: asks its sampler for indices, calls `dataset[i]` per index, collates into a batch | `DataLoader(dataset, ..., sampler=sampler)` |
| ↳ Sampler (part of DataLoader) | which indices this rank takes, in what order | `DistributedSampler(dataset, num_replicas=world_size, rank=rank)` |
| ↳ Dataset (part of DataLoader) | index `i` → ONE sample, never a batch | `SyntheticDataset` |
| DDP | wraps the model; all-reduces **gradients** during `backward()` | `DistributedDataParallel(model)` |

Build order ≠ run order. In code the Dataset is created first (DataLoader needs it
as an argument); at run time the DataLoader drives: sampler → `dataset[i]` → batch.

- torchrun does NOT split data (sampler), average gradients (DDP), or move the
  model to the GPU (my code).
- `batch_size`, `shuffle`, `sampler`, `num_workers` are DataLoader settings,
  not Dataset ones.
- `num_workers` = helper CPU processes per rank that run `dataset[i]` + collate
  ahead (not ranks).
- DDP averages gradients, not weights. Weights stay identical because DDP
  broadcasts rank 0's weights once at construction, then every rank applies
  the same averaged gradient with the same optimizer.

```text
epoch
 └── step = optimizer.step() on one batch     global_batch = batch_size × world_size

e.g. 2000 samples, 4 ranks, batch_size=32
with sampler:    2000 / 4 = 500 per rank → ceil(500/32) = 16 steps per rank per epoch
without sampler: each rank sees all 2000 → ceil(2000/32) = 63 steps (4× the work, same model)
global batch = 32 × 4 = 128 samples per optimizer.step()
len % world_size ≠ 0 → the sampler pads by repeating a few indices (unless drop_last=True)
```

### Without vs With DistributedSampler

*Does skipping `DistributedSampler` mean every rank just re-processes the
same data?*

```bash
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.dataloader_benchmark --no-sampler      # every rank: full dataset

uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.dataloader_benchmark                   # default: disjoint shards
```

```text
┌─ --no-sampler ─────────────────┐   ┌─ default (with sampler) ───────┐
│ rank 0 → full dataset          │   │ rank 0 → 1/N of dataset        │
│ rank 1 → full dataset          │   │ rank 1 → 1/N of dataset        │
│  = duplicate work, same data   │   │  = disjoint, dataset once      │
│                                │   │                                │
│ +ranks       → NO speedup      │   │ +ranks       → ≈linear speedup │
│ SUM(throughput) → inflated N×  │   │ 4 ranks      → ≈4× faster      │
└────────────────────────────────┘   └────────────────────────────────┘
```

```text
no sampler + shuffle=False → every rank gets identical batches → identical gradients
→ average of identical gradients = the same gradient
→ same model as 1 rank, no speedup; no error is raised
(in any case, with or without shuffle, every rank processes the whole dataset)
```

```text
x[:3] converges to ≈1.2587 for almost every index (sin+cos iteration) —
look at indices/total_samples above to tell ranks apart, not x.

sampler.set_epoch(epoch) only stores the epoch; the shuffle (seed + epoch)
happens when the loader starts iterating, and only with shuffle=True —
here shuffle=False, so it has no visible effect.
```

### One Training Iteration: CPU → GPU → DDP

```text
DataLoader (sampler → dataset[i] → collate) → CPU batch ──.to("cuda")──▶ GPU batch
                                                                             │
                                                                          forward
                                                                             │
                                                                           loss
                                                                             │
                                                          backward  (+ DDP AllReduce, overlapped)
                                                                             │
                                                                     optimizer.step()

DataLoader slow → queue empty → next(loader) waits → GPU starves
                                        (low GPU util ≠ GPU bottleneck)
```

<details>
<summary>Why CUDA is asynchronous relative to the CPU</summary>

```text
CPU                          GPU
model(x) → enqueue kernels →
returns immediately              ... executing kernels ...

host only blocks on: .cpu(), explicit synchronize(), or a dependent op
in the same stream
```
</details>

### Three Kinds of "Sync"

```text
torch.cuda/mps.synchronize()   dist.barrier()             DDP AllReduce (in backward())
host ↔ own GPU work            rank ↔ all other ranks      rank ↔ all other ranks
wait only, no data moved       wait only, no data moved    wait + combine gradients
─────────────────────────────  ──────────────────────────  ──────────────────────────
CUDA calls are async: an       explicit rendezvous: every   a straggler stalls everyone
un-synced timer measures       rank waits until the last    HERE, not at a barrier
submission, not completion     one arrives                  (see Straggler Lab)
                                                            this lab's dist.reduce(dst=0,
                                                            SUM) is reduce-to-one — only
                                                            rank 0 gets it
```

### Precision checks

```text
"DDP averages weights"             → DDP averages GRADIENTS; weights stay equal as a result
"Dataset returns a batch"          → Dataset returns ONE sample; DataLoader makes batches
"torchrun splits the data"         → torchrun launches + sets RANK/WORLD_SIZE/MASTER_ADDR/PORT; the sampler splits
"no sampler → error / wrong model" → no error; same model as 1 rank, just no speedup
"barrier = all-reduce"             → barrier only waits; all-reduce waits AND combines
"zero_grad resets to the averaged grad" → backward ADDS (+=) into .grad; zero_grad clears it each step (2.x: .grad = None, not 0)
"workers = ranks"                  → workers are helper processes INSIDE one rank
"set_epoch always reshuffles"      → it only stores the epoch; the loader's next iteration shuffles (seed + epoch), and only with shuffle=True
"total time / samples = training speed" → only if sum(steps) ≈ total; here ~95% was worker start/restart/shutdown
"Dataset → DataLoader (Dataset runs first)" → build order only; at run time the DataLoader calls dataset[i]
"persistent_workers=True restarts workers" → True = workers persist; False (default) restarts them every epoch
"the optimizer computes gradients"         → autograd computes them in backward(); the optimizer only updates weights
"autograd is part of DDP"                  → autograd always runs; DDP only hooks into it to average grads
```

## Part 2 — Why Training Is Slow

### Measuring step time correctly

*Does "total time ÷ samples" give the real training speed?*

```bash
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.dataloader_benchmark --num-workers 2
```

```text
step 0              ≈ 1000× the median step   (worker start = warmup)
slowest step        = first step of epoch 1   (workers shut down + restart)
sum(step times)     ≈ ½ of elapsed            (rest = final worker shutdown)
epoch-1 restart     ≈ ½ of elapsed on its own
overall             ≈ 95% worker start/restart/shutdown, real steps ≈ 5%
                    → reported throughput ≈ 20× too low
```

```text
epoch 0 [warmup | steady steps...] → kill workers + spawn new → epoch 1 [...] → kill workers
                                     ^ persistent_workers=False (default)
```

- Check `sum(step times) ≈ total` before trusting a throughput number.

```text
persistent_workers=True   → workers PERSIST across epochs → no epoch-boundary restart
                            → ≈ halves the run above (first start + final shutdown remain)
persistent_workers=False  → (default) kill + respawn workers every epoch      (the slow run above)
```

- Use True when the Dataset is the same every epoch (the usual case).
- Keep False when the Dataset object changes between epochs (curriculum, hard-example
  mining, new data each epoch) — persistent workers keep their OLD copy of the Dataset.
- Or time only steady steps (skip warmup + epoch boundaries).

### Where does one DDP step's time go? (torch.profiler)

*Is the slow part data, forward, backward, or the optimizer, and does
communication overlap backward?*

```bash
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.ddp_profiler.p1_profile_step
# then drag traces/rank0.json into https://ui.perfetto.dev
```

A trace = a timeline of what ran, when, and for how long. `record_function` labels
a block; `schedule(wait=1, warmup=1, active=3)` skips the first (slow) steps.

What you see (CPU, gloo, 2 ranks; approximate): forward ≈ 2.8 ms, backward ≈ 19 ms,
data ≈ 0.4 ms (synthetic `randn`, so nearly free), optimizer small.
`gloo:all_reduce` runs on separate threads, 2 calls per step (6 in 3 recorded steps)
= 2 buckets: L8 alone (~4.2 MB), then the other 7 layers (~29.4 MB).

```text
main thread  [data][forward][ backward: compute ....|...... wait ......|copy][opt]
gloo thread                   [bucket 0: L8]
gloo thread                                         [bucket 1: L7 … L1]
                              └─ overlaps compute   └─ starts as compute ends
                                                       = exposed wait
```

- backward ≈ 7× forward instead of the usual ≈ 2×: gradient compute alone is ≈ 2×;
  the rest is mostly `backward()` waiting for bucket 1's all-reduce.
- Overlap is real but only for the small bucket 0; bucket 1 cannot start until
  its last gradient (L1) is ready.
- Default ≠ `--bucket-cap-mb 25`: left unset, the first bucket's cap is 1 MB (→ 1 + 7
  layers, small one first). Passing 25 applies to the first bucket too (→ 7 + 1, as in
  [the bucket lab](#bucket-size-when-does-all-reduce-start-bucket_cap_mb)).

#### Reading the trace: data wait

*A batch takes 30 ms to prepare and training takes ~25 ms. Where does the time go
with 0 workers vs 2?*

```bash
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.ddp_profiler.p1_profile_step --slow-data-ms 30 --workers 0
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.ddp_profiler.p1_profile_step --slow-data-ms 30 --workers 2
# traces: traces/rank0_data30ms_w0.json, traces/rank0_data30ms_w2.json
```

What you see (CPU, gloo, 2 ranks): with 0 workers, `1_data` is the widest block,
≈ 56% of the step (the main process loads every batch itself). With 2 workers,
`1_data` almost disappears and the whole step gets ≈ 2.7× faster; forward,
backward and optimizer barely change.

```text
worker 1: [batch 1 · 30ms][batch 3 · 30ms]...
worker 2:      [batch 2 · 30ms][batch 4 · 30ms]...
main:     [wait][train][train][train]...   ← the queue always has the next batch
```

- How to read a trace: long data block = data wait · long tail after backward =
  exposed communication · comm thread overlapping backward = hidden (free).
- Workers needed ≥ batch-prep time ÷ step time (e.g. 120 ms ÷ 25 ms → 5).
- More workers isn't free: each is a CPU process per rank (cores, RAM for its
  Dataset copy and prefetched batches).
- Rule: find the widest block, fix that first, re-profile.

### CPU Contention Lab

*Does adding more DataLoader workers always help?*

```bash
podman run --rm -it ghcr.io/syenpark/pytorch-ddp:latest \
  torchrun --standalone --nproc-per-node=4 \
  -m training.dataloader_benchmark --num-workers 0   # then try 2, 4; --work 500
```

```text
too few workers  → input starvation
right number     → better throughput
too many         → CPU contention / context switching → throughput may drop
```

<details>
<summary>DDP ranks vs DataLoader workers — different processes</summary>

```text
torchrun --nproc-per-node=2
├── DDP rank 0 (process) → DataLoader(num_workers=4) → 4 worker processes
└── DDP rank 1 (process) → DataLoader(num_workers=4) → 4 worker processes
= 2 training processes + 8 DataLoader worker processes (a worker is a
  process, not a thread)

keep num_workers=0 while scaling --nproc-per-node, so ranks are the only
variable
```
</details>

### Straggler Lab

*What does one slow rank do to synchronous DDP?*

```bash
podman run --rm -it ghcr.io/syenpark/pytorch-ddp:latest \
  torchrun --standalone --nproc-per-node=4 \
  -m training.dataloader_benchmark_straggler --num-workers 0
```

```text
rank 0,1,3  forward ───────────▶ backward ─┐
rank 2      forward → SLEEP(0.5s) → backward   ← injected straggler
                                             ↓
                   AllReduce waits for rank 2 → global throughput drops

per-rank loader_time/forward_time/backward_time timers each miss the 0.5s
(it sits between forward and backward) — only elapsed/throughput show it.

Compare against -m training.dataloader_benchmark (no straggler, same
world size) to see the gap.
```

### Training Performance Troubleshooting Map

```text
Throughput low
  ├── next(loader) slow?            → DataLoader / CPU / storage starvation
  ├── .to(device) slow?             → device-transfer bottleneck
  ├── forward/backward slow?        → GPU compute bottleneck
  └── one rank slower than others?  → straggler / DDP sync (Part 1)
```

```text
observe CPU pressure:  vmstat 1 | pidstat -u 1 | pidstat -w 1 | top
low GPU utilization does NOT automatically mean a GPU bottleneck
```

## Part 3 — GPU Timing and Profiling

*Does a fast-returning GPU call mean the GPU actually finished?*

```bash
uv run python training/gpu_inference_timing.py
uv run python training/gpu_inference_profiling.py        # CUDA if available, else MPS
uv run python training/gpu_inference_profiling.py --device mps   # or --device cuda
```

```text
y = model(x_gpu)   → returns quickly, GPU still computing
y.cpu()             → CPU blocks until GPU actually finishes

CPU submission time ≠ GPU completion time

MPS run  → Instruments trace
CUDA run → gpu_inference_cuda_trace.json (chrome://tracing / TensorBoard)
```

<details>
<summary>Where the pipeline stalls, when GPU compute is fast but batches
arrive slowly</summary>

```text
DataLoader → prefetch queue → next(loader) → CPU batch → .to(device) → GPU compute
                                   GPU idle? → queue empty (DataLoader slow)
                                             → or H2D transfer itself slow
```
</details>

[Colab TensorBoard GPU profiling example](https://colab.research.google.com/drive/1zIQs4xS_cmJJhHvyKpmmPW6xXtTXgH5Y#scrollTo=iCT4ynRMDmuF)

## Part 4 — Checkpoint and Resume (DDP unit 4)

*If every rank dies mid-epoch, can I resume and end with exactly the same weights?*

Script: [ddp_checkpoint/c1_checkpoint.py](./ddp_checkpoint/c1_checkpoint.py)
(gloo, 2 ranks, CPU-friendly).

```bash
# 1) reference, no crash
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.ddp_checkpoint.c1_checkpoint --ckpt /tmp/ckpt.pt --fresh
# 2) all ranks die mid-epoch 2
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.ddp_checkpoint.c1_checkpoint --ckpt /tmp/ckpt.pt --fresh --crash-at-epoch 2
# 3) resume → FINAL checksum == run 1
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.ddp_checkpoint.c1_checkpoint --ckpt /tmp/ckpt.pt --resume
# 4) redo 2), then resume with weights only → different checksum
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
  -m training.ddp_checkpoint.c1_checkpoint --ckpt /tmp/ckpt.pt --resume --no-opt-state
```

<details><summary>zsh shortcut (alias, since <code>$R</code> doesn't word-split in zsh)</summary>

```bash
alias R='uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 -m training.ddp_checkpoint.c1_checkpoint --epochs 4 --ckpt /tmp/ckpt.pt'
R --fresh                                                   # reference
R --fresh --crash-at-epoch 2                                # die mid-epoch 2
R --resume                                                  # continue
R --fresh --crash-at-epoch 2 && R --resume --no-opt-state   # weights only
```

</details>

What you see: run 3 prints `loaded epoch 1`, restarts epoch 2 from its
beginning, and ends with the same FINAL checksum as run 1 — bit-identical,
epoch-2 loss included. Run 4 (weights restored, momentum not) ends with a
different checksum.

```text
epoch 0 ─save─ epoch 1 ─save─ epoch 2 ──✗ crash (half of epoch 2 lost)
                        │
               resume ──┘ load {model, optimizer, epoch, rng}
                          start_epoch = 1 + 1 → set_epoch(2) → same shuffle

save:  rank 0 only (weights identical on all ranks) → write .tmp → os.replace (atomic)
       barrier → nobody starts the next epoch before the file exists
load:  every rank reads the same file (map_location), into ddp.module (the inner model)
lost work = everything since the last save
```

What the checkpoint holds, and why:

- `ddp.module.state_dict()` — weights. `.module` is the model inside the DDP
  wrapper, so keys have no `module.` prefix.
- `optimizer.state_dict()` — momentum / Adam moments; without it the next updates differ.
- `epoch` — where to continue; `sampler.set_epoch(epoch)` reproduces the same shuffle.
- RNG state — dropout / augmentation randomness continues the same way.

Save interval trade-off (example: 60-min epochs, 1-min save): save per epoch →
a crash loses up to 60 min; save every 10 min → lose ≤ 10 min, but 6× more
time spent saving. Pick the interval from how often failures happen.

- Checkpoint = weights **+ optimizer state + epoch + RNG**. Weights alone resume
  a *different* run (momentum restarts at 0); no error, just different results.
- Resume granularity = the save interval: everything since the last save is
  redone, so save often enough that a crash is cheap.

Precision checks:

- Run 4's different final weights come from the lost momentum, not randomness.
- All ranks calling `torch.save` on the same path → racing writers; save on rank 0 only.

## Part 5 — DDP on GPUs: Scaling Efficiency

*Do 2 GPUs give 2× the throughput of 1, and how much does NCCL comm cost?*

```bash
# on a 2-GPU Linux box (NCCL)
uv run torchrun --standalone --nproc-per-node=1 -m training.ddp_gpu.g1_scaling
uv run torchrun --standalone --nproc-per-node=2 -m training.ddp_gpu.g1_scaling
uv run torchrun --standalone --nproc-per-node=2 -m training.ddp_gpu.g1_scaling --profile  # traces/g1_w2_rank*.json
nvidia-smi topo -m                                                     # which road EXISTS (NV12 = 12 NVLinks)
NCCL_DEBUG=INFO uv run torchrun --standalone --nproc-per-node=2 -m training.ddp_gpu.g1_scaling 2>&1 | grep via  # which road is USED
NCCL_P2P_DISABLE=1 uv run torchrun --standalone --nproc-per-node=2 -m training.ddp_gpu.g1_scaling  # force the detour
uv run torchrun --standalone --nproc-per-node=1 -m training.ddp_gpu.g1_scaling --batch 512  # more compute per step
uv run torchrun --standalone --nproc-per-node=2 -m training.ddp_gpu.g1_scaling --batch 512
# macOS dry run (CPU + gloo fallback, numbers meaningless)
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 -m training.ddp_gpu.g1_scaling
```

Setup: rented pod, 2× A100 SXM 80GB in one server, torch 2.8, NCCL. Single runs.
Prints one JSON line (median step time, samples/s); data is pre-placed on the
device, so only compute + comm is timed.

```text
scaling efficiency = samples/s(2 GPUs) / (2 × samples/s(1 GPU))
                      same per-GPU batch on both → ideal = 1.0

1 GPU:  [fwd][bwd ........][opt]
2 GPUs: [fwd][bwd ........][wait?][opt]     ← exposed all-reduce = the gap below 1.0
                 └ NCCL stream ─┘           (overlaps on its own stream, unlike gloo on CPU)
```

What you see — NVLink vs host-memory detour:

- batch 64 over NVLink: ≈78% efficiency.
- `NCCL_P2P_DISABLE=1`: ≈16% efficiency, step ≈5× slower, 2 GPUs slower than 1.
  The flag turns off ALL direct GPU↔GPU access (NVLink and PCIe), so data detours
  through host RAM (log says `via SHM` instead of `via P2P`).
- `--batch 512`: ≈96%. Same road, same gradient size; longer compute hides the comm.
- `--bucket-cap-mb 5 / 25 / 100`: each layer has 64 MiB of grads and is never split.
  Caps 5 and 25 are both below one layer → same 8 buckets (trace: 8 all-reduce
  calls per step, one layer each); cap 100 → 2 layers per bucket, 4 buckets.
  Step time only a few % apart (single runs, may be noise).
  So what: the cap decides *when* to send, not the maximum bucket size.

Trace (`--profile`): compute and NCCL kernels run on two separate GPU streams.

- NVLink: ≈70% of NCCL time overlaps compute (hidden).
- P2P off: NCCL ≈10× longer, only ≈6% hidden.
- The CPU side of a step is ≈2.5× shorter than the GPU side: the CPU only launches
  kernels, so call `torch.cuda.synchronize()` before reading the clock.

```text
NVLink    compute  [fwd][bwd ..............]  [opt]
          NCCL           [ar ..........]           ← mostly under compute

P2P off   compute  [fwd][bwd ..............]                                [opt]
          NCCL           [ar ...............................................]  ← sticks out
```

- Comm cost ≈ gradient size ÷ road bandwidth; it is free only if compute can hide it.
- "More GPUs got slower" → check `topo -m` (road exists), then the `via` log (road used).
- One metric can mislead: measure the whole step, then profile.

### DataLoader at scale on GPU

*Is the GPU waiting for data, and which DataLoader knob fixes it?*

```bash
# on the 2-GPU pod
torchrun --nproc-per-node=2 -m training.ddp_gpu.g2_dataloader --workers 0
torchrun --nproc-per-node=2 -m training.ddp_gpu.g2_dataloader --workers 8
torchrun --nproc-per-node=2 -m training.ddp_gpu.g2_dataloader --workers 8 --pin-memory
torchrun --nproc-per-node=2 -m training.ddp_gpu.g2_dataloader --workers 8 --pin-memory --non-blocking --prefetch-factor 4
# macOS dry run (CPU + gloo)
uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 \
    -m training.ddp_gpu.g2_dataloader --workers 2 --batch 8 --steps 10
```

Setup: 2 GPUs, batch 64 per GPU, 3×224×224 samples, 0.5 ms simulated CPU cost per
sample (sleep, not real decoding).

- workers 0 → 2: data wait ≈80% → ≈3% of the step, throughput ≈2.3×.
- workers 2 → 8: almost no further gain.
- `+ --pin-memory`: ≈3× faster step. Likely cause: the slow copy from pageable host
  memory to the GPU (likely, not profiled yet).
- `+ --non-blocking --prefetch-factor 4`: a few % more (may be noise).
- Total ≈7.7× throughput vs workers 0.

```text
one step:  [next(loader)][.to(device)][fwd][bwd][opt]
           └ data_wait ┘ └ host→GPU copy: NOT in data_wait
```

- data_wait only times `next(loader)`; the `.to(device)` copy comes after it, so a
  low data_wait does not prove the input pipeline is fine.

## Appendix

```text
Environment
  M2 MacBook
  ├── Podman → Linux PyTorch DDP container (CPU DDP + Gloo)
  └── MPS GPU timing (local, no container)
```

[./ddp_buckets](./ddp_buckets/) for DDP concepts:

| # | File | Run | What to look at |
| --- | ------ | ----- | ----------------- |
| 1 | c1_ddp_buckets.py | `uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 -m training.ddp_buckets.c1_ddp_buckets [--bucket-cap-mb 1] [--grad-accum 4 [--no-sync]]` | broadcast at construction, bucket order, hook times inside backward, all-reduce count |
| 2 | c2_ring_allreduce.py | `uv run torchrun --nproc-per-node=4 --master_addr=127.0.0.1 --master_port=29500 -m training.ddp_buckets.c2_ring_allreduce` | bytes sent = 2(N-1)/N x S, result matches dist.all_reduce |
| 3 | c3_cost_model.py | `uv run python -m training.ddp_buckets.c3_cost_model` | when comm stops hiding behind backward; FSDP memory |
| 4 | c4_fsdp_by_hand.py | `uv run torchrun --nproc-per-node=4 --master_addr=127.0.0.1 --master_port=29500 -m training.ddp_buckets.c4_fsdp_by_hand` | sharded weights give the same answer as DDP with 1/N memory |
| 5 | c5_hang_demo.py | `uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 -m training.ddp_buckets.c5_hang_demo --mode skip` | a skipped collective = hang -> timeout error |

[./ddp_checkpoint](./ddp_checkpoint/) for checkpoint / resume (Part 4):

| # | File | Run | What to look at |
| --- | ------ | ----- | ----------------- |
| 1 | c1_checkpoint.py | `uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 -m training.ddp_checkpoint.c1_checkpoint --ckpt /tmp/ckpt.pt --fresh [--crash-at-epoch 2]`, then `--resume [--no-opt-state]` | resumed FINAL checksum == uninterrupted run; without optimizer state it differs |

[./ddp_profiler](./ddp_profiler/) for the DDP step timeline (Part 2):

| # | File | Run | What to look at |
| --- | ------ | ----- | ----------------- |
| 1 | p1_profile_step.py | `uv run torchrun --nproc-per-node=2 --master_addr=127.0.0.1 --master_port=29500 -m training.ddp_profiler.p1_profile_step [--slow-data-ms 30 --workers 0\|2]` | exposed all-reduce wait at the end of backward; early bucket overlapping compute; data wait vs workers |

[./ddp_gpu](./ddp_gpu/) for GPU scaling (Part 5):

| # | File | Run | What to look at |
| --- | ------ | ----- | ----------------- |
| 1 | g1_scaling.py | `uv run torchrun --standalone --nproc-per-node=1\|2 -m training.ddp_gpu.g1_scaling [--profile]` | scaling efficiency 2 GPUs vs 1; NCCL all-reduce overlapping backward |
| 2 | g2_dataloader.py | `torchrun --nproc-per-node=2 -m training.ddp_gpu.g2_dataloader --workers 0\|8 [--pin-memory] [--non-blocking] [--prefetch-factor 4]` | data wait % of step vs workers; step time with pin_memory |
