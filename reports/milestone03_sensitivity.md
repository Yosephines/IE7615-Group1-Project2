# Milestone 3: Parameter sensitivity

**Yosephine Tong | Group 1**

Stable Diffusion v1.5 was tested across three dimensions: guidance, sampling steps and sampler. Eight combinations covered guidance 5/7.5, 10/25 steps and DDIM/DPM-Solver++ 2M. Two extra settings tested guidance 15 and 50 steps. Every setting used the same 16 validation captions and ten seeds, producing 1,600 outputs. The model, resolution and trained noise schedule stayed fixed.

CLIP measured caption similarity, LPIPS measured visual variation across seeds, and runtime measured processing seconds per image in batches of five on one RTX 3060. Neither CLIP nor LPIPS measured complete image quality. Paired comparisons used the same valid cases, and uncertainty intervals resampled whole captions.

| Sampler | Guidance | Steps | CLIP similarity | LPIPS variation | Seconds/image |
|---|---:|---:|---:|---:|---:|
| DDIM | 7.5 | 10 | 0.3219 | 0.6112 | 1.31 |
| DDIM | 7.5 | 25 | 0.3212 | 0.6451 | 2.96 |
| DPM++ | 5 | 25 | 0.3185 | 0.6646 | 2.98 |
| DPM++ | 7.5 | 10 | 0.3221 | 0.6668 | 1.32 |
| DPM++ | 7.5 | 25 | 0.3221 | 0.6659 | 2.97 |
| DPM++ | 15 | 25 | 0.3218 | 0.6747 | 2.98 |
| DPM++ | 7.5 | 50 | 0.3198 | 0.6655 | 5.75 |

Guidance 7.5 improved caption similarity over 5 across the combined experiment; guidance 15 added no clear gain. At guidance 7.5, DPM++ produced almost identical average scores at 10 and 25 steps, while ten steps used 56% less processing time. Fifty steps nearly doubled the baseline runtime and slightly reduced caption similarity.

DPM++ produced more visual variation than DDIM, while extra steps increased variation mainly for DDIM. This did not establish better image quality. Matched galleries showed cleaner details in some 25-step clock, boat and food images, but counting, anatomy and object-placement errors persisted.

These findings supported guidance 7.5, ten steps for quick previews, and selective use of 25 steps for additional detail. One filtered zebra image was retained as a failure; paired scores used 159 common prompt-seed cases. File hashes, starting noise, step counts and saved scores passed verification. The study informed parameter selection on validation captions; held-out FID/IS results remained separate.

![Caption similarity, runtime and visual variation](../results/milestone03_sensitivity/tradeoffs.png)

The notebook contained the full ten-setting table, paired uncertainty intervals, interaction checks and matched galleries. All numerical results were saved in `results/milestone03_sensitivity/`.
