# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal, openrouter
- Team lead: @dotvignesh
- Branch of the public fork that holds the final code: muse-glimmer-sft-kernels

## What changed and why

On the GPU, Muse Glimmer 30B's LoRA step ran eager fp32 norms and unfused elementwise ops. At short sequences the
host's Python and autograd work set the pace. Triton kernels now run the sandwich norms
(`halo/kernels/sandwich_norm.py`), the q/k norm with query scale and rotary (`qk_norm_rope.py`) and the attention's
sigmoid gate (`sigmoid_gate.py`). A chunked `lm_head` and cross-entropy kernel (`fused_head_ce.py`) never builds the
`[tokens, vocab]` logits. The MLP runs on Halo's fused GLU kernel, and single-span batch-1 rows run on FA4's dense
kernel.

For the host, LoRA linears that share an input run as one autograd function (`halo/models/lora_forward.py`). Each
decoder layer runs as three (`halo/models/families/muse_glimmer_layer.py`), and module walks come from a cache
(`halo/models/module_walks.py`). Every path has a `HALO_` switch, on by default, its own eligibility checks with a
fallback to the slower path, and a test against the eager or fp64 reference.

## Result

3,980.3 to 5,932.7 tokens/s/GPU, the geometric mean over the row's points: a gain of 1.4905 (+49.05%), with all 11
points outside noise and no slowdown. The kit's `compare.py run` measured both sides on one B300: Muse Glimmer
30B with LoRA, bf16, 25 steps, seed 42, 3 interleaved repeats a side against base 71fadc48. Every check passed on
every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band and loss_mean.

| Point | Base tokens/s/GPU | Ours | Peak GiB, base / ours |
|---|---:|---:|---:|
| 1k, batch 1 | 1,702.7 | 2,495.1 | 61.0 / 58.8 |
| 1k, batch 32 | 4,630.1 | 7,012.7 | 165.9 / 92.0 |
| 2k, batch 1 | 3,449.1 | 5,334.8 | 64.4 / 59.8 |
| 2k, batch 16 | 4,603.5 | 6,967.1 | 165.9 / 92.0 |
| 4k, batch 1 | 4,150.9 | 6,167.7 | 71.2 / 61.9 |
| 4k, batch 12 | 4,543.0 | 6,844.2 | 220.0 / 109.2 |
| 8k, batch 1 | 4,362.2 | 6,403.2 | 84.7 / 66.2 |
| 8k, batch 7 | 4,488.5 | 6,732.7 | 247.1 / 117.8 |
| 16k, batch 1 | 4,444.4 | 6,478.8 | 111.8 / 74.8 |
| 16k, batch 3 | 4,454.6 | 6,589.3 | 220.0 / 109.2 |
| 32k, batch 1 (also the largest batch) | 4,341.8 | 6,342.1 | 165.9 / 92.0 |

The kit prints each side's median step-1 gradient norm without judging it. Ours runs higher at batch 1 from 8k up (8k
0.97 to 1.59, 16k 1.09 to 2.22, 32k 0.99 to 1.70). A bisect at 8k batch 1 traced it to the q/k kernel's one-warp
launch for the two-head key. One warp and four round a few tokens per thousand one bf16 step apart, with the same
relative L2 error against fp64 (output 2.61e-3, gradient 1.66e-3). The step-1 loss passes the kit's check. From step 2
on the runs agree: each launch's median norm over steps 2 to 25 falls inside the base repeats' spread at 8k and 32k
batch 1 (32k: 0.28 to 0.33 against 0.26 to 0.40) and a little wider at 16k (0.33 to 0.42 against 0.34 to 0.36).

Files: `competition/artifacts/final-70e149f0/` (`result.json`, `report.txt`, `driver.log`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

One B300, about 6 minutes from an empty scratch root and HF cache, the model download and data build included. The
full result comes from `compare.py run muse-glimmer-30b-sft-lora-1gpu --base 71fadc48426797d70e9f69a90944587dd86d839a
--repeats 3` and `compare.py report`.

## What it builds on

Nothing beyond Halo at `base_commit`.

## Limits

We measured one row: Muse Glimmer 30B, LoRA, one B300, bf16, 1k to 32k tokens. Multi-GPU recipes (FSDP2, TP, CP,
PP) can take other paths, and we did not measure them. The fused head logs `mean_token_accuracy` and no entropy,
as Liger's fused loss does. Each fast path has its own eligibility checks and falls back to the slower path for
calls it cannot serve, such as hooked modules, trainable norms or attention dropout. The 1k batch-1 point is
host-bound, so its gain moves with the host CPU; the final run's host was slower than the A/A run's.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @dotvignesh, 2026-12-05
