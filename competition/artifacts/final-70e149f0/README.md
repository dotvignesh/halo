# Final run of muse-glimmer-30b-sft-lora-1gpu, head 70e149f0 against base 71fadc48

We ran the reference kit unchanged on one NVIDIA B300 SXM6 AC (Modal, NGC PyTorch 26.03, torch 2.11.0+cu130,
transformers 5.24.1):

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
python scripts/benchmarks/reference/compare.py report <out>
```

The run took 4.8 hours: one discarded warm-up launch per side, then 3 interleaved repeats per side at each of the 11
points.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Peak GiB, base/head | Noise margin |
|---|---:|---:|---:|---:|---:|
| 1k, batch 1 | 1,702.7 | 2,495.1 | 1.465 | 61.0 / 58.8 | 10.2% |
| 1k, batch 32 | 4,630.1 | 7,012.7 | 1.515 | 165.9 / 92.0 | 1.0% |
| 2k, batch 1 | 3,449.1 | 5,334.8 | 1.547 | 64.4 / 59.8 | 6.2% |
| 2k, batch 16 | 4,603.5 | 6,967.1 | 1.513 | 165.9 / 92.0 | 1.0% |
| 4k, batch 1 | 4,150.9 | 6,167.7 | 1.486 | 71.2 / 61.9 | 1.0% |
| 4k, batch 12 | 4,543.0 | 6,844.2 | 1.507 | 220.0 / 109.2 | 1.0% |
| 8k, batch 1 | 4,362.2 | 6,403.2 | 1.468 | 84.7 / 66.2 | 1.0% |
| 8k, batch 7 | 4,488.5 | 6,732.7 | 1.500 | 247.1 / 117.8 | 1.0% |
| 16k, batch 1 | 4,444.4 | 6,478.8 | 1.458 | 111.8 / 74.8 | 1.0% |
| 16k, batch 3 | 4,454.6 | 6,589.3 | 1.479 | 220.0 / 109.2 | 1.0% |
| 32k, batch 1 (also the largest batch) | 4,341.8 | 6,342.1 | 1.461 | 165.9 / 92.0 | 1.0% |

Gain 1.490 (+49.0%) over 11 of 11 points, all 11 outside noise. Every check passed on every repeat (finite_loss,
batch_digests, order, data, step1_loss, loss_band, loss_mean). Geometric mean: 3,980.3 tokens/s/GPU base, 5,932.7
head.

This container's host CPU ran slower than the baseline A/A run's (base 1k batch 1: 1,702.7 here, 2,705.4 there).
The 1k and 2k batch-1 steps are host-bound, so their ratios and noise margins depend on the host.

Files: `result.json` (the kit's full record), `report.txt` (`compare.py report`), `driver.log` (the run's driver
output).
