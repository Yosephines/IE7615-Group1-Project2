# Milestone 3: quantitative evaluation — Dario Garza

## Methodology
We evaluated frozen Stable Diffusion v1.5 using DPM-Solver++ 2M, 25 steps,
guidance 7.5, full text conditioning, and 512 × 512 output. We used one fixed
seed per caption from the project's 100-image COCO evaluation split. The real
reference images used the team's aspect-preserving gray-padding preprocessing.
The 16 earlier baseline captions were included; no parameter selection used
those captions according to the repository's evaluation policy.

## Results
FID was 195.868 for 100 generated and 100 reference images, using
TorchMetrics Inception-v3 features (2,048 dimensions, float64, antialiasing).
Generated IS was 9.247 ± 0.542; reference IS was
9.884 ± 0.829. IS used five splits of 20 images;
the ± values are split standard deviations, not confidence intervals.
All 0 safety-flagged outputs were retained.

## Interpretation
Lower FID indicates closer real/generated feature distributions. Higher IS
reflects confident and diverse ImageNet predictions. At this sample size,
FID is biased and its covariance estimates are rank deficient. These results
are preliminary and are not directly comparable with published large-sample
COCO scores. Neither metric measures prompt alignment; the team's separate
alignment analysis is needed to interpret semantic successes and failures.
There is no second configuration in this section, so these values alone do
not demonstrate an improvement over the baseline.

## Reproducibility
Run: 84880e1e9acb. Source repository commit: d70952c513e34aa845a6146c998b9411ccb2d821.
See protocol.json, scheduler.json, evaluation_manifest.csv, samples.csv,
reference_files.csv, metrics.csv, and the saved PNG images. The manifest
retains image sources and licenses. Figures: inception_scores.png and
evaluation_gallery.png.
