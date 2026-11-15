---
title: Milestone 2 Generated Samples Gallery
---

<div class="doc-head">
<div class="course">IE 7615EDGE: Deep Learning for AI · Generative Project · Group 1 · Milestone 2</div>
<h1>Generated Samples Gallery</h1>
<div class="authors">Baseline: Aditi Rao · Conditioning strength: Dario Garza · Guidance scale: Yosephine Tong · Noise schedule and sampling: Murat Akca</div>
</div>

All images come from the frozen `stable-diffusion-v1-5` model at 512 × 512 with an empty negative prompt. Unless a panel says otherwise, generation used the PNDM sampler, 25 steps, guidance scale 7.5 and full text conditioning (α = 1). Each panel lists its prompts, seeds and the setting that changes. Images within a comparison share the same initial noise, so differences come from the setting alone. Full-size files and complete logs are in the repository folders named under each panel.

## A. Baseline conditional generation

<figure class="w80">
<img src="figures/m2/baseline_gallery.jpg" alt="Baseline gallery">
<figcaption>Figure A. Sixteen prompts from the Milestone 1 baseline set, one image each. PNDM, 25 steps, guidance 7.5. Notebook <code>04_baseline_conditional_generation.ipynb</code>; file <code>reports/milestone2_baseline_gallery.png</code>.</figcaption>
</figure>

<div class="small">

| ID | Prompt | Seed | ID | Prompt | Seed |
|--|--------------------------|--|--|--------------------------|--|
| p01 | A kitchen with a center white island topped with a bowl of greens. | 42 | p09 | A newly married couple walking down a street. | 50 |
| p02 | Three pastry desserts and two glasses of wine are on a table. | 43 | p10 | The skateboarder wears headphones while jumping to grab his board. | 51 |
| p03 | A waterway under a bridge with people sitting down and a woman taking a photo. | 44 | p11 | A clean industrial kitchen with no one in it | 52 |
| p04 | A black and white cat sitting on top of a chair. | 45 | p12 | A woman in a living room with a dog. | 53 |
| p05 | A woman holding a small cake with lit candles. | 46 | p13 | a male tennis player in white shorts is playing tennis | 54 |
| p06 | A flock of animals stand on the road near mountains. | 47 | p14 | A green netted bed in a light filled bedroom. | 55 |
| p07 | Baseball memorabilia is displayed in glass stacked casings. | 48 | p15 | Three fire hydrants in front of a huge building. | 56 |
| p08 | The two cats are laying beside of the computer on the keyboard. | 49 | p16 | A white toilet sitting next to a trash can in a restroom. | 57 |

</div>

The baseline prompts come from the evaluation split and were already shown in Milestone 1. They are shown here only as the reference behaviour of the pipeline; no setting was chosen from them.

<div class="page-break"></div>

## B. Conditioning strength (text weight α)

<figure class="half">
<img src="figures/m2/conditioning_alpha.jpg" alt="Conditioning strength">
<figcaption>Figure B. Four validation prompts with the text embedding weighted by α = 0 (empty prompt only), 0.5 and 1 (normal pipeline). PNDM, 25 steps, guidance 7.5. At α = 0 the image ignores the caption; at α = 1 the main subjects appear (cars on a street, a skateboarder, trains in a station, two girls with doughnuts). α = 0.5 keeps the setting but often drops or changes the key object: a station hall without a train, roller skates instead of a skateboard, two girls without doughnuts. The α = 1 images were pixel-identical to the standard pipeline for all 20 tested prompts. Notebook <code>05_text_encoder_integration.ipynb</code>; files <code>results/images/</code>, <code>results/run_logs.csv</code>.</figcaption>
</figure>

<div class="page-break"></div>

## C. Guidance scale

<figure>
<img src="figures/m2/guidance_examples.jpg" alt="Guidance examples">
<figcaption>Figure C1. Guidance 1, 3, 5, 7.5, 10 and 15 on two validation prompts (v001, seed 1001; v047, seed 2001). PNDM, 25 steps. Guidance 1 barely follows the caption; 5–7.5 gives the clearest scenes; at 10–15 colours become saturated and the giraffe scene gains an extra animal.</figcaption>
</figure>

<figure>
<img src="figures/m2/guidance_summary.png" alt="Guidance summary">
<figcaption>Figure C2. CLIP image-text similarity over 16 validation prompts × 3 seeds (left), and the follow-up on the other 84 validation prompts comparing guidance 5 and 15 with 7.5 (middle: alignment, right: variation between seeds). Notebook <code>06_guidance_scale_experiment.ipynb</code>; files <code>results/guidance_scale/</code>.</figcaption>
</figure>

<div class="page-break"></div>

## D. Sampler and number of steps

<div class="two">
<figure><img src="figures/m2/sampler_steps_v001.jpg" alt="Samplers and steps, v001"></figure>
<figure><img src="figures/m2/sampler_steps_v047.jpg" alt="Samplers and steps, v047"></figure>
</div>

<figure><figcaption>Figure D. Four samplers (rows) at 10, 25 and 50 steps (columns) for v001 "A man is flying a kite at the beach." and v047 "Two large giraffes inside a fenced area interact with one another", seed 1001, guidance 7.5, trained noise schedule. DDIM, PNDM and DPM-Solver++ 2M settle on the same scene, and DPM-Solver++ already gives it at 10 steps. DDPM adds new noise at every step: at 10 steps the image is grainy, and at 25–50 steps it is clean but shows a different scene. PNDM at 10 steps has colour artefacts. Each tile shows the CLIP image–text score. Notebook <code>07_noise_schedule_sampling.ipynb</code>; files <code>results/noise_schedule/</code>.</figcaption></figure>

<div class="page-break"></div>

## E. Noise schedule and timestep spacing

<figure class="w80">
<img src="figures/m2/schedule_v001.jpg" alt="Noise-schedule variants, v001">
</figure>

<figure class="w80">
<img src="figures/m2/schedule_v047.jpg" alt="Noise-schedule variants, v047">
<figcaption>Figure E1. The same prompts and seed with 25 steps and different noise-schedule settings; DDIM 100 is the reference. Changing the spacing of the timesteps (leading vs trailing) or using Karras sigmas changes only small details. Swapping the trained <code>scaled_linear</code> betas for <b>linear</b> betas gives over-saturated, high-contrast images; for v047 the safety checker returned a black image ("safety block"). <b>Cosine</b> betas give washed-out colours and a changed layout. The model must be sampled with the noise levels it was trained on.</figcaption>
</figure>

<figure class="half">
<img src="figures/m2/schedule_curves.png" alt="Noise schedules">
<figcaption>Figure E2. The three beta schedules: fraction of the original signal kept at each training timestep (left) and the signal-to-noise ratio (right). Linear betas remove signal much faster in the middle of the range, and cosine betas keep more signal early and remove it later than the trained schedule.</figcaption>
</figure>

All 17 settings × 3 seeds for each of the 16 sweep prompts are in <code>results/noise_schedule/galleries/</code> (one sheet per prompt, every tile labeled with its setting). Per-image settings, CLIP scores, timings and safety flags are in <code>results/noise_schedule/run_metrics.csv</code>.
