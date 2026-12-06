---
title: Milestone 3 Draft Final Report
---

<section class="cover">
<div class="cover-course">IE 7615EDGE: Deep Learning for AI</div>
<div class="cover-project">Generative Project</div>
<div class="cover-title">Text-To-Image Generation Using<br>Transformer And Diffusion Models</div>
<div class="cover-milestone">Milestone 3: Evaluation and Analysis<br><span class="cover-sub">Draft of the final report</span></div>
<div class="cover-group">Group 1</div>
<div class="cover-names">Murat Akca<br>Aditi Rao<br>Dario Garza<br>Yosephine Tong</div>
<div class="cover-emails">akca.m@northeastern.edu<br>rao.aditi3@northeastern.edu<br>garza.d@northeastern.edu<br>tong.yo@northeastern.edu</div>
<div class="cover-repo"><b>Git Repo Link:</b> <a href="https://github.com/Yosephines/IE7615-Group1-Project2">github.com/Yosephines/IE7615-Group1-Project2</a></div>
<div class="cover-date"><b>Submission Date:</b> December / 05 / 2026</div>
</section>

## 1. Introduction

Our project builds a text-to-image system from two pretrained parts: a Transformer text encoder (CLIP [2]) and a latent diffusion image generator (Stable Diffusion v1.5 [1]). We do not train the model. We study how the text conditions the generator and how the sampling settings change the result. Milestone 1 prepared 1,000 COCO caption–image pairs with fixed splits. Milestone 2 made the text-conditioning path explicit and compared guidance scales, samplers, step counts and noise schedules on validation captions.

Milestone 3 measures the system on **held-out captions it has never been tuned on** and answers two questions: *how good is the pipeline, numerically?* and *where does it succeed and fail, and why?* This draft reports four analyses: (1) FID and Inception Score, (2) prompt-to-image alignment, (3) a parameter-sensitivity study across guidance, steps and sampler, and (4) a comparison of five pipeline variants, from the Milestone 1 baseline to our chosen setting, on the same captions, seeds and metrics.

## 2. Background

**Latent diffusion.** Stable Diffusion [1] generates in the 64 × 64 × 4 latent space of an autoencoder. A U-Net removes noise step by step, starting from Gaussian noise; the VAE decoder turns the final latent into a 512 × 512 image. **Text conditioning.** The caption is encoded by the CLIP ViT-L/14 text Transformer [2] into 77 token vectors of size 768, which the U-Net reads through cross-attention at every step. **Classifier-free guidance** [3] runs the U-Net with and without the caption and pushes the prediction away from the unconditional one by a scale *s*; *s* = 1 means no guidance. **Samplers** decide how the noise is removed: PNDM [6] is the pipeline default, DDIM [5] is deterministic, and DPM-Solver++ 2M [7] is a second-order solver made for few steps.

**Metrics.** FID [9] compares the mean and covariance of Inception-v3 features of generated and real images (lower is better). Inception Score [10] rewards images that an ImageNet classifier labels confidently and a set that covers many classes (higher is better); it never looks at real photos or captions. KID [11] compares the same features with a kernel and, unlike FID, is unbiased for small sets. CLIPScore-style alignment [8] is the cosine between the CLIP embeddings of an image and its caption.

## 3. Methodology and Experimental Setup

**Pipeline.** Frozen `stable-diffusion-v1-5` (revision `451f4fe`), float16, 512 × 512, empty negative prompt, full text weight (α = 1, the integration from notebook 05), safety checker on. Initial noise is drawn on the CPU from a fixed seed, so a seed gives the same start on every device and in every variant.

**Data and splits.** COCO 2017 captions split by image: 800 development, 100 validation and 100 evaluation pairs. **All settings were chosen on validation captions** (Milestone 2 and the sensitivity study). The 100 evaluation captions are used only in this milestone, once, to report results; nothing was tuned on them.

<div class="small">

| Analysis (notebook, owner) | Images | Metrics | Hardware |
|------------------------|---------------------------------|-----------------|------|
| 1. Quantitative (08, Dario Garza) | 100 evaluation captions + 100 real | FID, IS | Colab T4 |
| 2. Qualitative (09, Aditi Rao) | the same 100 | CLIP, human review | Colab |
| 3. Sensitivity (10, Yosephine Tong) | 16 validation × 10 seeds × 10 = 1,600 | CLIP, LPIPS, time | RTX 3060 |
| 4. Comparison (11, Murat Akca) | 100 evaluation × 5 variants + 1,000 real | FID, KID, IS, CLIP, time | M1 Max |

</div>

<p class="small">Table 1. The four analyses. Settings for 1 and 2: DPM-Solver++ 2M, 25 steps, guidance 7.5.</p>

**Metric settings.** FID, KID and IS use the TorchMetrics/torch-fidelity Inception-v3 network with the same settings everywhere (2,048 pool features, float64 statistics; IS from 5 splits of 20). The real reference set is the 100 evaluation photos, padded to a square with gray bars as in the dataset preprocessing. Alignment uses CLIP ViT-B/32, a different CLIP model from the generator's text encoder. All analyses share this metric code, so their numbers can be compared directly. Differences between variants are paired by caption, with 95% bootstrap intervals over captions.

## 4. Results

### 4.1 Quantitative evaluation: FID and Inception Score

Notebook 08 generated one image for each of the 100 evaluation captions with the chosen setting (DPM-Solver++ 2M, 25 steps, guidance 7.5, seeds 10001–10100) and compared them with the 100 real photos. **FID was 195.9** and the **Inception Score 9.25 ± 0.54**, against 9.88 ± 0.83 for the real photos (± is the spread over 5 splits of 20 images). No output was blocked by the safety checker.

These numbers need a yardstick: 100 images cannot estimate a 2,048 × 2,048 covariance, so FID is strongly biased upwards (published COCO scores use 10,000–30,000 images). Table 2 applies the same metrics to real photos.

<div class="small">

| Set of 100 images, compared with … | FID | KID × 1000 |
|--------------------------------------|------|------|
| Real COCO photos (validation, 8 development sets) … the evaluation photos | 198 – 211 | −1.2 – 0.9 |
| Generated, chosen setting … the evaluation photos | 195.9 | 6.0 |
| Evaluation photos … the 9 other real sets (mean) | 204 | −0.5 |
| Generated, chosen setting … the 9 other real sets (mean) | 217 | 8.9 |
| Generated, chosen setting … evaluation photos centre-cropped instead of padded | 192.6 | 1.8 |

</div>

<p class="small">Table 2. What FID and KID mean with 100 images (notebook 11). KID is unbiased for small sets [11], so real-versus-real sets score about 0.</p>

Three points follow. (1) An FID of 196 is **inside the range of two real photo sets** (198–211); it is this low only because the generated images show the same captions as the reference photos. Like for like, against other real photos, generated images score 217 and real photos 204. (2) **KID separates generated from real images** where FID cannot: about 0 for real photos, 6–9 × 10⁻³ for generated ones. (3) **Preprocessing matters.** The real photos are padded to a square with gray bars; generated images have none. With centre-cropped photos KID drops from 6.0 to 1.8 × 10⁻³ (FID moves by 3), so about 70% of the KID gap comes from the bars, in line with the known sensitivity of these metrics to resizing and cropping [12]. Inception Score uses neither real photos nor captions; it rates the generated set close to real photos and separates only clear failures (Section 4.4).

### 4.2 Qualitative prompt-to-image alignment

Notebook 09 scored all 100 images with CLIP: **mean 0.314** (SD 0.028, range 0.230–0.380). It then reviewed 15 images by eye: the five highest, the five closest to the median and the five lowest by CLIP. Each was rated on objects, attributes, relations, counts, context and coherence. Four of the five high-scoring images were judged *strong*, but so were one medium and one low image. The review found clear failure patterns: missing or tiny objects (the person near a train, e031; the boat, e073), wrong counts (one beer instead of a flight, e015), wrong physical relations (surfer and board, e100), wrong text placement (the letter K on the light instead of the sign, e044), unclear group interactions (crowd watching a crowd, e046) and odd anatomy (e078). The model gets the overall scene right more reliably than relations between several objects.

<figure class="w72">
<img src="../../results/milestone03_comparison/figures/comparison_grid_short.jpg" alt="Matched images">
<figcaption>Figure 1. Four captions from the qualitative review: the real COCO photo and the five variants of Section 4.4 (same seed). The text is wrong in every variant (e044); without guidance the kitten and the hydrants disappear; the crowd caption scores low even for the real photo (e046). Six captions: notebook 11.</figcaption>
</figure>

To see which prompt types succeed and fail, notebook 11 groups all 100 captions by the COCO object categories of the real photo and by simple caption rules (a number word, a spatial relation, a busy scene with 5+ object types), and scores each real photo with the same CLIP model (Figure 2).

<figure class="w60">
<img src="../../results/milestone03_comparison/figures/category_alignment.png" alt="Alignment by prompt group">
<figcaption>Figure 2. Left: mean CLIP of the generated images (chosen setting) by prompt group, with 95% bootstrap intervals, and of the real photos. Right: each caption's generated image against its real photo.</figcaption>
</figure>

**Insights.** (1) Generated images score *higher* than the real photos (0.315 vs 0.290; higher for 72% of captions): the generator draws exactly what the caption names, while a photo also contains much else. A higher CLIP score is not a more correct image. (2) No prompt group is clearly weaker (all intervals overlap); captions with numbers or spatial relations score as high as others although the review found count and relation errors. CLIP checks that the named objects are present, not counts or layout. (3) Some low scores come from the caption: the crowd, parked-train and kitchen captions also score low for their real photos. (4) The largest shortfalls against the real photo are groups of people (e099, e041), counts ("two cooked hot dogs", e034), animal groups (e062) and signs (e075): multi-object scenes are the main failure mode.

### 4.3 Parameter sensitivity

Notebook 10 varied three dimensions together on 16 validation captions with ten seeds each (1,600 images): **sampler** (DDIM vs DPM-Solver++ 2M), **steps** (10 vs 25) and **guidance** (5 vs 7.5), plus guidance 15 and 50 steps. It measured CLIP alignment, LPIPS variation between seeds [13] and time per image. Effects are paired by caption and averaged over the other dimensions (95% intervals over captions).

<div class="small">

| Change | CLIP change [95% CI] | Variation (LPIPS) change | Time per image |
|----------------|-----------------|---------------|-----------|
| Guidance 5 → 7.5 | **+0.0034 [+0.0011, +0.0057]** | +0.008 | same |
| Guidance 7.5 → 15 | −0.0003 [−0.0036, +0.0029] | +0.009 (n.s.) | same |
| Steps 10 → 25 | −0.0004 [−0.0023, +0.0015] | +0.020 | 1.3 → 3.0 s |
| Steps 25 → 50 | **−0.0023 [−0.0046, −0.0004]** | 0.000 | 3.0 → 5.7 s |
| Sampler DDIM → DPM-Solver++ | +0.0010 [−0.0015, +0.0036] | **+0.042** | same |

</div>

<figure class="w52">
<img src="../../results/milestone03_sensitivity/tradeoffs.png" alt="Sensitivity trade-offs">
<figcaption>Figure 3. Notebook 10, RTX 3060: alignment against time (left) and against variation between seeds (right).</figcaption>
</figure>

Guidance is the only dimension that clearly moves alignment, and only up to 7.5. The number of steps mainly costs time: 10 steps align as well as 25 at 56% less time, and 50 steps are slightly worse. The sampler changes variety rather than alignment: DPM-Solver++ gives more varied images across seeds than DDIM at the same score. None of the interactions between the three dimensions was significant. This agrees with Milestone 2, where DDIM, PNDM and DPM-Solver++ converged to the same images at 25 steps and DDPM [4] needed 50+ steps.

### 4.4 Comparative evaluation of pipeline variants

Notebook 11 compares five versions of the pipeline on the same 100 evaluation captions, the same seeds and the same metrics as Section 4.1 (500 images, Apple M1 Max). The Milestone 1 baseline is the default pipeline (PNDM). The other variants change one thing at a time from the chosen setting.

<div class="small">

| Variant (sampler, steps, guidance) | FID | KID ×10³ | IS | CLIP | CLIP vs baseline [95% CI] | s/img |
|------------------------------|-----|-----|------|------|---------------------|----|
| PNDM, 25, 7.5 (M1 baseline) | 202.6 | 7.8 | 9.55 | 0.313 | reference | 11.2 |
| **DPM-Solver++, 25, 7.5 (chosen)** | **196.5** | 6.0 | 9.43 | **0.315** | +0.001 [−0.002, +0.004] | 10.6 |
| DPM-Solver++, **10**, 7.5 (fast) | 201.8 | 7.3 | 9.86 | 0.311 | −0.002 [−0.006, +0.002] | **4.4** |
| DPM-Solver++, 25, **3** | 200.1 | **4.5** | 9.37 | 0.307 | **−0.006 [−0.011, −0.002]** | 10.8 |
| DPM-Solver++, 25, **1** (no guidance) | 236.2 | 14.9 | 7.91 | 0.264 | **−0.049 [−0.056, −0.042]** | 5.8 |
| Real evaluation photos | — | — | 9.88 | 0.290 | | |

</div>

<p class="small">Table 3. Comparative evaluation. FID and KID are against the 100 padded evaluation photos; IS ± split SD is 0.6–1.5; all intervals are plotted in notebook 11. Safety-checker blocks (black images, kept in FID/KID/IS): baseline 2, 10 steps 1, guidance 1 1, others 0.</p>

<figure class="w64">
<img src="../../results/milestone03_comparison/figures/tradeoffs.png" alt="Trade-offs">
<figcaption>Figure 4. Left: alignment against fidelity (KID); the blue line follows guidance 1 → 3 → 7.5. Right: fidelity against time per image.</figcaption>
</figure>

**Chosen setting vs Milestone 1 baseline.** Lower FID and KID at the same alignment and slightly less time. The FID difference (−6.1) is within noise for 100 images (interval −15.9 to +2.7), but against each of the nine other real photo sets the chosen setting has the lower FID, by 3–10 points. **Speed.** With 10 steps, DPM-Solver++ matches the baseline on every metric at 2.5× less time, so it is the right setting for previews and sweeps. **Guidance.** Without guidance every metric is much worse, and only 5% of captions score higher than at 7.5. Guidance 3 gives the most realistic images (lowest KID; with centre-cropped photos indistinguishable from real ones) but follows the caption less: the fidelity-versus-alignment trade-off of classifier-free guidance [3]. **Hardware.** The chosen setting generated on a Tesla T4 (Section 4.1) and on the M1 Max from the same noise gives FID 195.9 vs 196.5 and CLIP 0.3144 vs 0.3145. The device changes the numbers far less than any setting does.

## 5. Preliminary Discussion

**How good is the pipeline?** On held-out COCO captions the frozen Stable Diffusion v1.5 pipeline produces images whose Inception statistics are close to real photos: IS 9.4 vs 9.9, FID within the real-versus-real range, and KID 1.8–6.0 × 10⁻³ depending on preprocessing. CLIP alignment is high for almost every caption. Our tuning from validation data carried over to the held-out captions: the chosen setting is at least as good as the default pipeline, and the fast setting loses nothing measurable.

**Where does it fail, and why?** The failures are about *structure*, not about objects: counts, spatial and physical relations, written text and scenes with several groups of people or animals. A likely reason is that the CLIP text encoder compresses the caption into token features that name objects well but encode numbers and relations weakly, and cross-attention places each object word separately. Guidance strengthens what the caption names but does not repair relations: the galleries of notebook 10 show the same count and layout errors at every guidance level.

**What the metrics capture and miss.** FID and KID measure how photo-like the image statistics are, not whether the image matches its caption, and with 100 images FID cannot rank close variants. IS ignores both the caption and real photos. CLIP measures whether the named objects are present but rewards literal pictures over real photos and misses counts and relations. No single number answers both questions; the human review remains necessary.

**Limitations.** 100 captions with one image each give wide FID intervals; Inception and CLIP were trained on web images, not on our task; the safety checker blocked four harmless images (pizza, doughnut, cat); times are compared only within a study because the studies ran on different GPUs.

## 6. Ethical Considerations (outline for Milestone 4)

- **Misuse and misinformation:** realistic images of people and events from one sentence (dual use).
- **Bias:** 57 of the 100 evaluation photos contain people; the training data decides how "a man", "a woman" or "a crowd" looks. We will check gender and skin-tone variation across seeds.
- **Training data and consent:** Stable Diffusion was trained on web images without their authors' consent; our COCO photos keep their CC BY / BY-SA licenses (manifest).
- **Safety filtering:** the checker blocked harmless food and animal captions; both its false positives and its gaps are risks.
- **Transparency:** label generated images and publish the model, settings and generation logs.

## 7. Next Steps (Milestone 4)

Planned: (1) expand the ethics outline into a one-page reflection. (2) Curate the final gallery of successes and failures (counts, relations, text, groups). (3) Strengthen the numbers with more captions or seeds for FID/KID and a short structured human rating of counts and relations. (4) Clean the repository and prepare the presentation and the offline demo.

### Milestone 3 contributions

| Member | Contribution |
|-----|---------------------|
| Dario Garza | Quantitative evaluation: held-out generation, FID and Inception Score (notebook 08) |
| Aditi Rao | Qualitative prompt-to-image alignment analysis and human review (notebook 09) |
| Yosephine Tong | Parameter-sensitivity study: sampler × steps × guidance, 1,600 images (notebook 10) |
| Murat Akca | Comparative evaluation and metric analysis (notebook 11), draft report, repository |

### References

<div class="refs">

[1] R. Rombach, A. Blattmann, D. Lorenz, P. Esser and B. Ommer, "High-Resolution Image Synthesis with Latent Diffusion Models," CVPR, 2022.

[2] A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," ICML, 2021.

[3] J. Ho and T. Salimans, "Classifier-Free Diffusion Guidance," NeurIPS Workshop on Deep Generative Models, 2021.

[4] J. Ho, A. Jain and P. Abbeel, "Denoising Diffusion Probabilistic Models," NeurIPS, 2020.

[5] J. Song, C. Meng and S. Ermon, "Denoising Diffusion Implicit Models," ICLR, 2021.

[6] L. Liu, Y. Ren, Z. Lin and Z. Zhao, "Pseudo Numerical Methods for Diffusion Models on Manifolds," ICLR, 2022.

[7] C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li and J. Zhu, "DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models," arXiv:2211.01095, 2022.

[8] J. Hessel, A. Holtzman, M. Forbes, R. Le Bras and Y. Choi, "CLIPScore: A Reference-free Evaluation Metric for Image Captioning," EMNLP, 2021.

[9] M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler and S. Hochreiter, "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium," NeurIPS, 2017.

[10] T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford and X. Chen, "Improved Techniques for Training GANs," NeurIPS, 2016.

[11] M. Bińkowski, D. J. Sutherland, M. Arbel and A. Gretton, "Demystifying MMD GANs," ICLR, 2018.

[12] G. Parmar, R. Zhang and J.-Y. Zhu, "On Aliased Resizing and Surprising Subtleties in GAN Evaluation," CVPR, 2022.

[13] R. Zhang, P. Isola, A. A. Efros, E. Shechtman and O. Wang, "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric," CVPR, 2018.

</div>
