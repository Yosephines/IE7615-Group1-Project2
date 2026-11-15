---
title: Milestone 2 Logs and Summary
---

<div class="doc-head">
<div class="course">IE 7615EDGE: Deep Learning for AI · Generative Project · Group 1 · Milestone 2</div>
<h1>Training Logs and Summary</h1>
<div class="authors">Integration: Dario Garza · Baseline: Aditi Rao · Guidance scale: Yosephine Tong · Noise schedule, logs and summary: Murat Akca</div>
</div>

**No model was trained in Milestone 2.** We use the frozen pretrained Stable Diffusion v1.5 and study how it is conditioned and sampled, so there are no training loss curves. In their place we log every generation run (settings, seed, time, memory, safety flags, image hashes). We also record **sampler diagnostics**: how far the latent is from its final value at each denoising step. All logs are CSV/JSON files in `results/`, and the tests in `tests/test_milestone2.py` check that the numbers below follow from them.

## 1. Run inventory

<div class="small">

| Run (notebook, owner) | Images | Hardware | Seconds per image | Peak memory |
|------------------|------|--------|--------------|----------|
| Integration check (05, Dario) | 48 | Colab Tesla T4 | 4.29 (25 steps) | 3,258 MiB GPU |
| Baseline gallery (04, Aditi) | 16 | Colab GPU | not logged | not logged |
| Guidance scale (06, Yosephine) | 1,044 | RTX 3060 | 3.09 (25 steps); 1.77 at guidance 1 | 5,055 MiB GPU |
| Noise schedule and sampling (07, Murat) | 816 + 3 repeat | Apple M1 Max | 4.5 / 10.7 / 20.8 / 40.8 (10 / 25 / 50 / 100 steps) | 13.4 GiB MPS driver |

</div>

Logs: `results/run_logs.csv` and `summary.json` (05), `results/guidance_scale/run_metrics.csv` (06), `results/noise_schedule/*.csv` and `verification.json` (07). Generation time was about 3.5 minutes for the integration check, 53 minutes for the guidance sweep and 3.0 hours for the sampler sweep. Memory is measured differently on each device (CUDA peak allocation vs MPS driver memory, which also counts the CLIP scorer and the allocator cache), so it is compared only within a run. Within each run memory was flat: it does not depend on the guidance scale, the sampler or the number of steps.

## 2. Instabilities and problems

- **Prototype integration mismatch (fixed in notebook 05).** An early prototype encoded the caption and the empty text in one batch and interpolated even at α = 1. Its image differed from the standard pipeline (mean pixel error 3.6 on a test prompt). The final version encodes each text separately and passes the α = 1 embeddings unchanged, and all 20 comparisons became pixel-identical (error 0).
- **Safety checker.** It returned black images for 1 of 1,044 guidance images and 17 of 816 sampler images. Nine of the 17 came from one prompt and seed (v100, a bowl of bananas and sprinkles), six from linear betas (the over-saturated images of a noise schedule the model was not trained on) and three from DDPM at 10 steps. All are logged and left out of the metrics; for the guidance follow-up the flagged prompt was removed from every setting.
- **Guidance 1 is faster.** At guidance ≤ 1 the pipeline skips the unconditional branch, so it makes one U-Net pass per step instead of two (1.77 s vs 3.09 s per image). Time comparisons across guidance values must account for this.
- **No numerical failures.** No run produced NaN values or diverged. Re-generating one setting gave a pixel-identical image (difference 0), and all initial-noise and image hashes matched the logs.
- **Device differences.** The same seed gives different initial noise on CUDA and MPS unless the noise is drawn on the CPU. Notebooks 06 and 07 ran on different devices, so we compare settings within a notebook, never across notebooks.

## 3. Sampler diagnostics and compute

<figure class="w64">
<img src="figures/m2/convergence.png" alt="Sampler diagnostics">
<figcaption>Figure 1. Mean over 16 validation prompts × 3 seeds, 25 steps. Left: relative distance between the latent at each step and the final latent. Right: standard deviation of the latent values. DDIM, PNDM and DPM-Solver++ follow smooth, almost identical paths. DDPM starts further away and keeps extra noise to the end (std 0.94 vs 0.75–0.82). Data: <code>step_diagnostics.csv</code>.</figcaption>
</figure>

<figure class="w64">
<img src="figures/m2/quality_vs_compute.png" alt="Quality versus compute">
<figcaption>Figure 2. Alignment, distance to the 100-step DDIM result and variation between seeds against the number of steps (about 0.42 s per step on the M1 Max).</figcaption>
</figure>

## 4. What worked, what did not, what we will change

**Worked:**

- Passing explicit CLIP hidden states through `prompt_embeds` makes the conditioning path visible and testable without changing the model.
- Fixing the noise per prompt and seed and pairing comparisons by prompt gives tight intervals with only 16 prompts.
- Logging hashes made every run checkable after the fact.

**Did not work well:**

- The baseline notebook did not log runtime or memory.
- CLIP ViT-B/32 alignment differences between good samplers are tiny (±0.004). This metric cannot rank small differences in image quality.

**Next (Milestone 3):**

- Use DPM-Solver++ 2M with 20–25 steps (10 for fast sweeps), the trained noise schedule and guidance 7.5.
- Add an image-quality metric (for example FID or KID against the validation images) next to CLIP alignment.
- Log time and memory in every notebook with the same helper.
- Run the final comparison once on the evaluation split.
