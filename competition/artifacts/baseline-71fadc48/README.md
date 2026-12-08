# Baseline: muse-glimmer-30b-sft-lora-1gpu at 71fadc48

We measured the reference row on unchanged Halo at `base_commit` 71fadc48. The branch adds nothing outside
`competition/`, so every launch ran base code.

- Command: `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point <seq>x<batch>`, one launch per point, 25 steps, rate over steps 6 to 25.
- Hardware: one NVIDIA B300 SXM6 on Modal, image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with the checkout mounted, torch 2.11.0+cu130, transformers 5.24.1, CUDA 13.2 (`env.txt`).
- Model and data: `meta-models/Muse-Glimmer-30B` at 1297fd7d, UltraChat `train_sft` rows built by `compare.py data`.
- A warm launch at 1024x1 ran first, so the measured launches carry no FA4 or Triton compiles.

These numbers set our reference for previews. They are not a judged result: each point has one launch and no
paired head, so no noise margin applies. The judged result comes from `compare.py run` at 3 repeats per side.

Largest batch: the runner tried the kit's cap (65,536 tokens per micro-batch, at most 32 rows) and halved on
out-of-memory. 65,536 tokens did not fit at 2,048 or 4,096 tokens; 32,768 did, at 165.9 GiB allocated. The kit
bisects after its doubling search and may settle on another batch, such as 12 at 4,096 tokens.

Status: the largest-batch points at 4,096 to 32,768 tokens are still running.

| Point | Phase | Outcome | Tokens/s/GPU | Peak allocated (GiB) | Peak reserved (GiB) | Seconds to step 1 | Step-1 loss |
|---|---|---|---:|---:|---:|---:|---:|
| 1024x1 | warm | fits | 2,007 | 61.0 | 61.9 | 82.5 | 0.9759 |
| 1024x1 | batch1 | fits | 2,087 | 61.0 | 61.9 | 46.6 | 0.9759 |
| 2048x1 | batch1 | fits | 3,722 | 64.4 | 65.8 | 50.1 | 1.1915 |
| 4096x1 | batch1 | fits | 4,279 | 71.2 | 73.6 | 55.5 | 1.0678 |
| 8192x1 | batch1 | fits | 4,420 | 84.7 | 88.7 | 49.0 | 1.0047 |
| 16384x1 | batch1 | fits | 4,477 | 111.8 | 119.4 | 50.9 | 0.8823 |
| 32768x1 | batch1 | fits | 4,363 | 165.9 | 180.8 | 55.5 | 0.8993 |
| 1024x32 | max | fits | 4,643 | 165.9 | 180.8 | 58.5 | 0.8748 |
| 2048x32 | max | does not fit | - | - | - | - | - |
| 2048x16 | max | fits | 4,634 | 165.9 | 180.8 | 53.0 | 0.9052 |
| 4096x16 | max | does not fit | - | - | - | - | - |

Files: `summary.jsonl` holds one entry per launch, `<point>.measure.json` the kit's measurement with batch
digests and kit hashes, and `<point>.launch.log.gz` the full training log.
