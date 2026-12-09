# Baseline: muse-glimmer-30b-sft-lora-1gpu at 71fadc48

We ran the reference kit unchanged on one NVIDIA B300 SXM6 (Modal, image `halo:blackwell-1.3.0`, torch 2.11.0+cu130,
transformers 5.24.1):

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 3
python scripts/benchmarks/reference/compare.py report <out>
```

The head, 29b871f1, adds files under `competition/` only, so both sides ran the same Halo code. This A/A run gives
the base rate at every point, the largest batch the kit's search finds, and the noise margin a change has to clear.

| Point | Base tokens/s/GPU | Peak allocated (GiB) | Noise margin |
|---|---:|---:|---:|
| 1k, batch 1 | 2,705.4 | 61.0 | 3.5% |
| 1k, batch 32 | 4,605.6 | 165.9 | 1.0% |
| 2k, batch 1 | 3,724.7 | 64.4 | 2.1% |
| 2k, batch 16 | 4,578.6 | 165.9 | 1.0% |
| 4k, batch 1 | 4,207.1 | 71.2 | 1.7% |
| 4k, batch 12 | 4,522.6 | 220.0 | 1.0% |
| 8k, batch 1 | 4,344.9 | 84.7 | 1.0% |
| 8k, batch 7 | 4,449.9 | 247.1 | 1.0% |
| 16k, batch 1 | 4,411.7 | 111.8 | 1.0% |
| 16k, batch 3 | 4,388.8 | 220.0 | 1.0% |
| 32k, batch 1 (also the largest batch) | 4,301.4 | 165.9 | 1.0% |

Gain 1.000 over 11 of 11 points, every check passed on every repeat (finite_loss, batch_digests, order, data,
step1_loss, loss_band, loss_mean). Geometric mean of the base rates: 4,163.1 tokens/s/GPU.

Files: `result.json` (the kit's full record), `report.txt` (`compare.py report`), `driver.log` (the run's driver
output).
