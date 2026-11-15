---
title: Milestone 2 Report
---

<section class="cover">
<div class="cover-course">IE 7615EDGE: Deep Learning for AI</div>
<div class="cover-project">Generative Project</div>
<div class="cover-title">Text-To-Image Generation Using<br>Transformer And Diffusion Models</div>
<div class="cover-milestone">Milestone 2</div>
<div class="cover-group">Group 1</div>
<div class="cover-names">Murat Akca<br>Aditi Rao<br>Dario Garza<br>Yosephine Tong</div>
<div class="cover-emails">akca.m@northeastern.edu<br>rao.aditi3@northeastern.edu<br>garza.d@northeastern.edu<br>tong.yo@northeastern.edu</div>
<div class="cover-repo"><b>Git Repo Link:</b> <a href="https://github.com/Yosephines/IE7615-Group1-Project2">github.com/Yosephines/IE7615-Group1-Project2</a></div>
<div class="cover-date"><b>Submission Date:</b> November / 15 / 2026</div>
</section>

## 1. Project Overview and Objectives

Project 2 builds a text-to-image system from two parts: a Transformer text encoder (CLIP [2]) and a diffusion image generator (Stable Diffusion v1.5 [1]). Milestone 1 prepared the dataset (1,000 COCO 2017 image–caption pairs with fixed splits), checked the CLIP embedding pipeline and produced a first set of baseline images. Milestone 2 joins the two parts into one pipeline that we control and measure. It has five objectives:

1. **Integration:** pass CLIP text embeddings into the diffusion model as an explicit conditioning signal, and document the path from text to image.
2. **Baseline conditional generation:** generate images for a fixed set of prompts and save the prompts, seeds and settings.
3. **Guidance scale:** compare at least three classifier-free guidance settings on the same prompts.
4. **Noise schedule and sampling:** compare samplers, numbers of steps and noise schedules, and their quality–compute trade-off.
5. **Logs and observations:** record runtime, memory, sampler diagnostics and problems, and summarize what worked.

All five are complete. This report summarizes the methods and results and what they mean for Milestone 3. The Canvas deliverables (integration write-up, samples gallery, training logs and summary) are separate PDFs in `reports/`, and every number below can be rebuilt from files in the repository.

## 2. Methodology

### 2.1 Integrated pipeline

We build on the pretrained `stable-diffusion-v1-5` pipeline and keep every weight frozen; nothing is trained or fine-tuned. Training a diffusion model from scratch would only reach very small image sizes on our compute, while the pretrained model lets us study conditioning at 512 × 512 on COCO-style scenes. The integration (notebook 05) makes the conditioning path explicit instead of handing a text string to the pipeline:

<div class="flow">
<div><b>1. Caption + empty text</b>CLIP tokenizer, padded to 77 tokens</div>
<div><b>2. Frozen CLIP text encoder</b>ViT-L/14 text Transformer; hidden states [1, 77, 768] for each text</div>
<div class="custom"><b>3. Conditioning control</b>h(α) = h(empty) + α · (h(text) − h(empty)); α = 1 is the normal pipeline</div>
<div><b>4. Classifier-free guidance</b>[h(empty); h(α)] → [2, 77, 768]; scale <i>s</i> mixes the two predictions</div>
<div><b>5. Seeded noise</b>latent [1, 4, 64, 64] from a fixed seed</div>
<div><b>6. U-Net + scheduler</b>cross-attention reads the text states at every step; the scheduler sets the noise levels and the update rule</div>
<div><b>7. VAE decoder</b>latent [4, 64, 64] → 512 × 512 RGB image</div>
<div><b>8. Safety checker, logs</b>image, seed, settings, time and memory saved</div>
</div>

<p class="small">Figure 1. Text → embedding → conditioning → image. The shaded box is the team's addition. A forward hook confirmed that the U-Net receives a [2, 77, 768] conditioning tensor and a [2, 4, 64, 64] latent at each step (the two halves are the unconditional and conditional branches of guidance).</p>

The 77 × 768 token states (not CLIP's pooled 512-dimensional embedding from Milestone 1) are what the U-Net's cross-attention layers expect. The integration adds two functions, `encode_text_explicitly()` and `generate_with_conditioning()`, and passes the embeddings through the pipeline's `prompt_embeds` and `negative_prompt_embeds` inputs. The weight α lets us turn the text signal down without changing the guidance scale. The later experiments reuse this path at α = 1, and the guidance and sampler notebooks assert that it gives exactly the same embeddings as the standard pipeline encoder.

### 2.2 Experiment protocol

- **Prompts and splits.** Settings are compared on validation captions only. The guidance and sampler experiments use the same 16 evenly spaced validation prompts and three seeds per prompt (1001, 2001, 3001); the guidance follow-up adds the other 84 validation prompts. The baseline gallery reuses the 16 Milestone 1 prompts from the evaluation split with seeds 42–57 to show the reference behaviour. No setting was chosen from them (Section 4).
- **Controlled comparisons.** Within each experiment every setting starts from the same initial noise for a given prompt and seed, so differences come from the setting, not from the random draw. Noise hashes are logged and checked.
- **Metrics.** *Alignment:* cosine similarity between CLIP ViT-B/32 image and caption embeddings, as in CLIPScore [11]. ViT-B/32 is a different model from the generator's ViT-L/14 encoder, so the generator is not scored by its own encoder. *Variation:* 1 − cosine between the CLIP image features of the three seeds of a prompt. *Convergence:* latent distance to a 100-step DDIM reference for the same prompt and seed. We also log seconds per image, U-Net calls, memory and safety-checker flags. Differences between settings are paired by prompt and given 95% bootstrap intervals over prompts.
- **Sampler diagnostics.** With no training there is no loss curve. Instead, the sampler experiment logs at every denoising step how far the current latent is from the final latent.

### 2.3 Environment

| Part | Owner | Hardware and software |
|----------|------|-----------------|
| Baseline generation (notebook 04) | Aditi Rao | Google Colab GPU; Diffusers, float16 |
| Integration (notebook 05) | Dario Garza | Colab Tesla T4; PyTorch 2.14.1, Diffusers 0.42.1, Transformers 5.22.1, float16 |
| Guidance scale (notebook 06) | Yosephine Tong | NVIDIA RTX 3060; PyTorch 2.10.0, Diffusers 0.35.2, Transformers 4.57.1, float16 |
| Noise schedule and sampling (notebook 07) | Murat Akca | Apple M1 Max (MPS); PyTorch 2.14.1, Diffusers 0.42.1, Transformers 5.22.1, float16 |

All runs use the `stable-diffusion-v1-5/stable-diffusion-v1-5` weights; notebooks 06 and 07 also pin the exact model revision. Because the hardware differs, times and memory are compared within an experiment, not across experiments. Package versions for notebook 07 and the tests are pinned in `requirements-gpu.txt`.

## 3. Implementation and Results

### 3.1 Integration check

The explicit path in Figure 1 reproduces the standard pipeline exactly. At α = 1, all 20 test prompts (4 validation prompts and the 16 baseline prompts) gave pixel-identical images to the original `StableDiffusionPipeline` call, with a mean absolute pixel difference of 0. On a Tesla T4 the 48 integration images took 4.29 s each (25 steps) with 3,258 MiB peak GPU memory. Lowering α shows that the U-Net really reads the text states. At α = 0 the images ignore the caption. At α = 0.5 they keep the setting but often lose or change the key object: a station hall without a train, roller skates instead of a skateboard (gallery, Figure B).

### 3.2 Baseline conditional generation

Notebook 04 generated one image for each of the 16 Milestone 1 baseline prompts (PNDM, 25 steps, guidance 7.5, seeds 42–57) through the integrated pipeline (gallery, Figure A). The main subjects appear in almost every image: a kitchen island, cats on a keyboard, a tennis player, fire hydrants. The typical errors from Milestone 1 remain: counts and secondary objects are not reliable (p02 asks for three desserts and two glasses of wine but shows many pastries and no glasses), and the framing can cut off the subject (p10 shows only the skateboarder's legs). These images are the reference behaviour that the parameter studies change one setting at a time.

### 3.3 Guidance scale

Notebook 06 compared classifier-free guidance [3] at scales 1, 3, 5, 7.5, 10 and 15 on the 16 sweep prompts × 3 seeds (288 images, PNDM, 25 steps). Alignment rose steeply from guidance 1 (CLIP 0.277) to 5 (0.320) and then stayed flat: 0.322 at 7.5, 0.319 at 10 and 0.323 at 15. The finalists 5, 7.5 and 15 were then run on the other 83 complete validation prompts (756 images; one prompt was removed after a safety-checker flag).

On these 83 prompts the CLIP alignment was 0.3134 at guidance 5, 0.3150 at 7.5 and 0.3163 at 15, and the variation between seeds was about 10% higher at 5 and 9% lower at 15 than at 7.5. Neither 5 nor 15 differs clearly from 7.5 in alignment (both 95% intervals include zero), but higher guidance clearly lowers the variation between seeds. In the examples, guidance 10–15 also gives saturated colours and, for the giraffe prompt, an extra animal (gallery, Figure C1). **Guidance 7.5 stays the default**; 5 is a reasonable choice when more variety is wanted.

### 3.4 Sampler, number of steps and noise schedule

Notebook 07 generated 816 images: 16 sweep prompts × 3 seeds × 17 settings, all at guidance 7.5. It compared four samplers (DDPM [4], DDIM [5], PNDM [6] and DPM-Solver++ 2M [7]) at 10, 25 and 50 steps, a 100-step DDIM reference and four noise-schedule variants at 25 steps: Karras sigmas [8], trailing timestep spacing [10], and linear or cosine [9] betas in place of the trained `scaled_linear` schedule. All hashes matched and a repeated generation was pixel-identical; 17 images blocked by the safety checker were left out. In the table, *To DDIM 100* is the latent RMSE to the 100-step DDIM result for the same prompt and seed (lower = closer).

<div class="small">

| Setting | Steps | CLIP | Change vs PNDM 25 [95% CI] | To DDIM 100 | s / image |
|------------------------------|-----|-----|-------------------|--------|-------|
| PNDM (pipeline default) | 25 | 0.318 | reference | 0.42 | 11.0 |
| DDIM | 25 | 0.320 | +0.002 [−0.002, +0.006] | 0.37 | 10.5 |
| DPM-Solver++ 2M | 25 | 0.318 | −0.001 [−0.004, +0.002] | **0.24** | 10.6 |
| DPM-Solver++ 2M | **10** | 0.321 | +0.002 [−0.002, +0.008] | 0.40 | **4.5** |
| DDIM | 10 | 0.317 | −0.001 [−0.007, +0.005] | 0.54 | 4.5 |
| DDPM | 10 | **0.261** | **−0.057 [−0.072, −0.043]** | 0.98 | 4.5 |
| DDPM | 50 | 0.313 | −0.006 [−0.012, +0.001] | 1.07 | 20.7 |
| DPM-Solver++ 2M, Karras sigmas | 25 | 0.318 | 0.000 [−0.003, +0.003] | 0.24 | 10.6 |
| DDIM, trailing timesteps | 25 | 0.320 | +0.002 [−0.002, +0.005] | 0.28 | 10.6 |
| DDIM, linear betas (not trained) | 25 | 0.309 | −0.010 [−0.021, +0.001] | 1.74 | 10.6 |
| DDIM, cosine betas (not trained) | 25 | 0.320 | +0.002 [−0.006, +0.010] | 0.49 | 10.6 |
| DDIM (reference) | 100 | 0.319 | +0.001 [−0.002, +0.003] | 0 | 40.8 |

</div>

<figure class="w72">
<img src="figures/m2/quality_vs_compute.png" alt="Quality versus compute">
<figcaption>Figure 2. Samplers against the number of steps (16 validation prompts × 3 seeds). Left: CLIP alignment. Middle: latent distance to the 100-step DDIM result. Right: variation between seeds. Time grows linearly with the steps and is the same for every sampler.</figcaption>
</figure>

Four results stand out:

1. **The deterministic samplers agree.** At 25 steps and above, DDIM, PNDM and DPM-Solver++ give the same alignment as the 100-step reference.
2. **DPM-Solver++ 2M is the most efficient.** At 10 steps it matches the PNDM-25 default and is closer to the reference image, at 2.4× less time.
3. **DDPM needs many steps.** It adds fresh noise at each step: at 10 steps the images are grainy and alignment drops by 0.057. Even at 50 steps it does not reach the reference.
4. **The model needs its trained noise levels.** Karras sigmas and trailing timestep spacing hardly change the images. Swapping the trained `scaled_linear` betas for linear betas makes images over-saturated and triggered 6 of the 17 safety blocks; cosine betas change colours and layout (gallery, Figure E1).

### 3.5 Runtime, memory and diagnostics

Time per image depends only on the number of U-Net calls (about 0.42 s per step on the M1 Max), and memory did not change with the sampler, steps or guidance scale. In place of a loss curve, the per-step distance to the final latent shows smooth, monotone convergence for DDIM, PNDM and DPM-Solver++, while DDPM keeps extra noise to the end. No run diverged or produced NaN values. Details are in the *Training Logs and Summary* PDF.

## 4. Analysis

**What worked.** Passing explicit CLIP hidden states through `prompt_embeds` keeps the standard pipeline's behaviour (pixel-identical) while making the conditioning path visible and controllable. Fixing the initial noise per prompt and seed, and pairing every comparison by prompt, gives intervals of about ±0.004 CLIP with only 16 prompts. That is narrow enough to separate a real effect (DDPM at 10 steps, −0.057) from noise. Hashes and repeat checks made each run verifiable.

**What the results mean.** Among good settings, the main differences are speed and variety, not alignment. Guidance trades variation between seeds for little alignment gain. The deterministic samplers all reach the same images, and DPM-Solver++ gets there with fewer steps. The noise schedule is fixed by training: the sampler and the timestep spacing are the safe things to tune, the beta schedule is not.

**Limitations.**

- CLIP ViT-B/32 alignment is a coarse measure. It does not measure image quality and cannot tell apart settings that differ by less than about 0.005.
- Sixteen sweep prompts and three seeds are enough for clear effects but not for small ones.
- The guidance and sampler studies ran on different hardware (RTX 3060 vs Apple M1 Max), so their times and memory are compared only within each study.
- The safety checker removed 18 images in total. Because linear betas lost the most images, their alignment drop is likely understated.

## 5. Next Steps (Milestone 3)

1. **Fix the generation settings from the validation results:** DPM-Solver++ 2M with 20–25 steps (10 for fast sweeps), the trained noise schedule and guidance 7.5.
2. **Add a quality metric** next to CLIP alignment, such as FID or KID against the validation images, and use more prompts for small differences.
3. **Build the final evaluation:** run the chosen setting once on the held-out evaluation split, with the same logging helper in every notebook.
4. **Prepare the demo** with prompt, guidance and sampler controls, using the integrated pipeline from notebook 05.

### Milestone 2 contributions

| Member | Contribution |
|-----|---------------------|
| Dario Garza | Text encoder–diffusion integration and α control (notebook 05), integration write-up |
| Aditi Rao | Baseline conditional generation notebook (04) and baseline gallery |
| Yosephine Tong | Guidance-scale experiment: sweep and follow-up (notebook 06) |
| Murat Akca | Sampler and noise-schedule experiment (notebook 07), logs, gallery, report, repository |

### References

<div class="refs">

[1] R. Rombach, A. Blattmann, D. Lorenz, P. Esser and B. Ommer, "High-Resolution Image Synthesis with Latent Diffusion Models," CVPR, 2022.

[2] A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," ICML, 2021.

[3] J. Ho and T. Salimans, "Classifier-Free Diffusion Guidance," NeurIPS Workshop on Deep Generative Models, 2021.

[4] J. Ho, A. Jain and P. Abbeel, "Denoising Diffusion Probabilistic Models," NeurIPS, 2020.

[5] J. Song, C. Meng and S. Ermon, "Denoising Diffusion Implicit Models," ICLR, 2021.

[6] L. Liu, Y. Ren, Z. Lin and Z. Zhao, "Pseudo Numerical Methods for Diffusion Models on Manifolds," ICLR, 2022.

[7] C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li and J. Zhu, "DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models," arXiv:2211.01095, 2022.

[8] T. Karras, M. Aittala, T. Aila and S. Laine, "Elucidating the Design Space of Diffusion-Based Generative Models," NeurIPS, 2022.

[9] A. Nichol and P. Dhariwal, "Improved Denoising Diffusion Probabilistic Models," ICML, 2021.

[10] S. Lin, B. Liu, J. Li and X. Yang, "Common Diffusion Noise Schedules and Sample Steps Are Flawed," WACV, 2024.

[11] J. Hessel, A. Holtzman, M. Forbes, R. Le Bras and Y. Choi, "CLIPScore: A Reference-free Evaluation Metric for Image Captioning," EMNLP, 2021.

</div>
