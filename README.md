# IE 7615 - Group 1 - Project 2

Text-to-image generation with a Transformer text encoder and Stable Diffusion.

## Start here

- **Milestone 4 (presentation and demo):** Open the [slides](presentation/index.html) in a browser (← → to move, N for speaker notes; PDF copy: [`presentation/slides.pdf`](presentation/slides.pdf)) and run the [live demo notebook](notebooks/12_live_demo.ipynb).

| Milestone 4 deliverable | File | Owner |
| --- | --- | --- |
| Presentation slides (HTML, offline; PDF copy) | [`presentation/index.html`](presentation/index.html), [`presentation/slides.pdf`](presentation/slides.pdf) | Murat Akca |
| Live demo notebook and saved demo images | [`notebooks/12_live_demo.ipynb`](notebooks/12_live_demo.ipynb), [`results/demo/`](results/demo/) | Murat Akca |

- **Milestone 3:** Read the [Milestone 3 draft final report](reports/milestone03_report.pdf). It answers *how good is the pipeline, numerically?* and *where does it succeed and fail, and why?* on 100 held-out evaluation captions, with FID/KID/IS, prompt-to-image alignment, a parameter-sensitivity study and a comparison of five pipeline variants.

| Milestone 3 deliverable | File | Owner |
| --- | --- | --- |
| Quantitative evaluation notebook (FID, Inception Score) | [`notebooks/08_quantitative_evaluation.ipynb`](notebooks/08_quantitative_evaluation.ipynb) | Dario Garza |
| Qualitative alignment notebook (CLIP, human review) | [`notebooks/09_qualitative_evaluation.ipynb`](notebooks/09_qualitative_evaluation.ipynb) | Aditi Rao |
| Parameter-sensitivity notebook (sampler × steps × guidance) | [`notebooks/10_parameter_sensitivity.ipynb`](notebooks/10_parameter_sensitivity.ipynb) | Yosephine Tong |
| Comparative evaluation notebook (five variants, FID/KID/IS/CLIP) | [`notebooks/11_comparative_evaluation.ipynb`](notebooks/11_comparative_evaluation.ipynb) | Murat Akca |
| Generated samples used in evaluation (images, prompts, seeds, hashes) | [`results/milestone03_quantitative_results/`](results/milestone03_quantitative_results/), [`results/milestone03_comparison/`](results/milestone03_comparison/), [`results/milestone03_sensitivity/galleries/`](results/milestone03_sensitivity/galleries/) | Dario Garza, Murat Akca, Yosephine Tong |
| Plots and tables | `figures/` and CSV files in the folders above, [`results/milestone03_qualitative/`](results/milestone03_qualitative/) | all |
| Sensitivity write-up | [`reports/milestone03_sensitivity.md`](reports/milestone03_sensitivity.md) | Yosephine Tong |
| Draft final report | [`reports/milestone03_report.pdf`](reports/milestone03_report.pdf) | Murat Akca |

- **Milestone 2:** Read the [Milestone 2 report](reports/milestone02_report.pdf). It covers the integrated text-to-image pipeline, baseline generation, the guidance-scale and sampler/noise-schedule experiments, and the plan for Milestone 3. The Canvas deliverables are the [integration write-up](reports/milestone02_integration_writeup.pdf), the [generated samples gallery](reports/milestone02_samples_gallery.pdf) and the [training logs and summary](reports/milestone02_logs_summary.pdf).

| Milestone 2 deliverable | File | Owner |
| --- | --- | --- |
| Baseline conditional generation notebook | [`notebooks/04_baseline_conditional_generation.ipynb`](notebooks/04_baseline_conditional_generation.ipynb) | Aditi Rao |
| Text encoder–diffusion integration notebook | [`notebooks/05_text_encoder_integration.ipynb`](notebooks/05_text_encoder_integration.ipynb) | Dario Garza |
| Guidance-scale experiment notebook | [`notebooks/06_guidance_scale_experiment.ipynb`](notebooks/06_guidance_scale_experiment.ipynb) | Yosephine Tong |
| Noise-schedule and sampler experiment notebook | [`notebooks/07_noise_schedule_sampling.ipynb`](notebooks/07_noise_schedule_sampling.ipynb) | Murat Akca |
| Integration write-up | [`reports/milestone02_integration_writeup.pdf`](reports/milestone02_integration_writeup.pdf) | Dario Garza |
| Generated samples gallery | [`reports/milestone02_samples_gallery.pdf`](reports/milestone02_samples_gallery.pdf) | Murat Akca (panels from all members) |
| Training logs and summary | [`reports/milestone02_logs_summary.pdf`](reports/milestone02_logs_summary.pdf) | Murat Akca |
| Milestone 2 report | [`reports/milestone02_report.pdf`](reports/milestone02_report.pdf) | Murat Akca |

- **Milestone 1:** Read the [Milestone 1 report](reports/milestone01_report.pdf). It summarizes the dataset, the CLIP embedding pipeline, the baseline generation and the plan. The other Milestone 1 documents are the [project proposal](reports/milestone01_proposal.pdf), the [dataset memo](reports/milestone01_dataset_memo.pdf) and the [baseline gallery and analysis](reports/milestone01_baseline_gallery_memo.pdf).

| Milestone 1 deliverable | File | Owner |
| --- | --- | --- |
| Dataset-preparation notebook | [`notebooks/01_dataset_preparation.ipynb`](notebooks/01_dataset_preparation.ipynb) | Yosephine Tong |
| CLIP text/image embedding notebook | [`notebooks/02_clip_embeddings.ipynb`](notebooks/02_clip_embeddings.ipynb) | Dario Garza |
| Baseline Stable Diffusion notebook | [`notebooks/03_stable_diffusion_generation.ipynb`](notebooks/03_stable_diffusion_generation.ipynb) | Aditi Rao |
| Dataset memo | [`reports/milestone01_dataset_memo.pdf`](reports/milestone01_dataset_memo.pdf) | Yosephine Tong |
| Baseline gallery and analysis | [`reports/milestone01_baseline_gallery_memo.pdf`](reports/milestone01_baseline_gallery_memo.pdf) ([full comparison sheet](reports/baseline_comparisons.png)) | Aditi Rao |
| Project proposal | [`reports/milestone01_proposal.pdf`](reports/milestone01_proposal.pdf) | Murat Akca |
| Milestone 1 report | [`reports/milestone01_report.pdf`](reports/milestone01_report.pdf) | Murat Akca |

## Setup

**Local (dataset notebook and reports).** Verified with Python 3.13.9. From the repo folder:

```sh
python3.13 -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ie7615-project2 --display-name "IE7615 Project 2"
```

Open the dataset notebook with this kernel and run all cells. The first run downloads the COCO annotations and the selected images; they stay local and are excluded from Git.

**Google Colab (CLIP and Stable Diffusion notebooks).** Open notebook 02 or 03 from GitHub in Colab (*File → Open notebook → GitHub*, or the "Open in Colab" badge in notebook 02), select a **T4 GPU** runtime and run all cells. Each notebook installs its Hugging Face packages in its first cell. Notebook 02 pins Transformers 5.20.1, Diffusers 0.41.0 and Accelerate 1.15.0 and reads `data/manifest.csv` from this repository. Notebook 03 reads `baseline_prompts.csv` and `manifest.csv` from the Colab working folder, so upload the two files from `data/` first. Model weights download from Hugging Face on the first run.

**Milestone 2 notebooks.** Notebooks 04 and 05 run on a Colab T4 GPU like notebook 03; each installs its packages in its first cell, and notebook 04 reads `baseline_prompts.csv` from the Colab working folder. Notebook 06 runs on a local CUDA GPU from the repository folder; its environment cell records the package versions it used. Notebook 07 and the tests use the local environment plus the pinned packages in `requirements-gpu.txt`:

```sh
python -m pip install -r requirements.txt -r requirements-gpu.txt
python project/scripts/noise_schedule_experiment.py run --device mps   # or cuda; about 3 hours on an Apple M1 Max
python -m pytest tests                                                  # CPU only, a few seconds
```

The run is resumable: it skips images that are already in its local cache (`results/noise_schedule/cache/`, not committed). On CUDA, install the CUDA build of the same torch version. `python project/scripts/noise_schedule_experiment.py analyze` rebuilds every table and chart from the committed CSV files without the model.

**Milestone 3 notebooks.** Notebooks 08 and 09 run on a Colab GPU and install their packages in the first cell. Notebook 10 runs on a local CUDA GPU from the repository folder. Notebook 11 uses the same local environment as notebook 07 (`requirements-gpu.txt` pins TorchMetrics and torch-fidelity at the versions of notebook 08):

```sh
python project/scripts/comparative_evaluation.py run         # 500 images, about 70 minutes on an Apple M1 Max (or cuda)
python project/scripts/comparative_evaluation.py references  # downloads the 900 validation/development COCO photos (local only)
python project/scripts/comparative_evaluation.py features    # Inception and CLIP features (CPU)
python project/scripts/comparative_evaluation.py analyze     # every table and figure in results/milestone03_comparison (CPU)
```

The generated images, logs and features are committed, so `analyze`, notebook 11 and the tests run without generating again.

**Inference and the Milestone 4 demo.** No model is trained in this project: all weights are frozen, and inference uses Stable Diffusion v1.5 at a pinned revision. With the same environment as notebook 11:

```sh
python project/scripts/demo.py generate "A red fox sitting on a wooden bench in a snowy park"   # one image, chosen setting
python project/scripts/demo.py generate "..." --seed 7 --steps 10 --guidance 7.5 --weight 1.0  # 10-step preview, text weight a
python project/scripts/demo.py prepare   # regenerates the 17 saved demo images in results/demo/ (about 3 minutes, Apple M1 Max)
python presentation/make_assets.py       # copies the slide images from results/ into presentation/assets/
```

The first run downloads the model weights (about 2.6 GB) into `data/raw/huggingface/`; afterwards the demo runs offline. [Notebook 12](notebooks/12_live_demo.ipynb) runs the same scenes live and falls back to the saved images in `results/demo/` if the model cannot be loaded. The slides need only a browser; to rebuild the PDF copy, open `presentation/index.html?print` in Chrome and print to PDF.

## Reproduce the reported numbers

| Result | How to rerun | Compare with |
| --- | --- | --- |
| Dataset: 1,000 pairs, splits, review counts | Run the [dataset notebook](notebooks/01_dataset_preparation.ipynb) locally. It rebuilds the subset and asserts that the manifest hash is unchanged. | [`data/manifest.csv`](data/manifest.csv), [dataset memo](reports/milestone01_dataset_memo.pdf) |
| CLIP pipeline: 7/8 and 30/32 image→text top-1 | Run the [CLIP notebook](notebooks/02_clip_embeddings.ipynb) on a Colab T4 | Saved outputs in the notebook, report Section 3.2 |
| Baseline gallery: 16 prompts, seeds 42–57, 25 steps | Run the [Stable Diffusion notebook](notebooks/03_stable_diffusion_generation.ipynb) on a Colab T4 | [`reports/baseline_comparisons.png`](reports/baseline_comparisons.png) |
| Integration: α = 1 pixel-identical to the pipeline for 20/20 prompts, 4.29 s/image on a T4 | Run the [integration notebook](notebooks/05_text_encoder_integration.ipynb) on a Colab T4 | [`results/summary.json`](results/summary.json), [`results/run_logs.csv`](results/run_logs.csv) |
| Guidance scale: 288 sweep + 756 follow-up images | Run the [guidance notebook](notebooks/06_guidance_scale_experiment.ipynb) on a CUDA GPU | [`results/guidance_scale/run_metrics.csv`](results/guidance_scale/run_metrics.csv) |
| Samplers and noise schedules: 816 images, 17 settings | `python project/scripts/noise_schedule_experiment.py run`, or run [notebook 07](notebooks/07_noise_schedule_sampling.ipynb) | [`results/noise_schedule/summary.csv`](results/noise_schedule/summary.csv), [`verification.json`](results/noise_schedule/verification.json) |
| Every Milestone 2 number quoted in the reports | `python -m pytest tests` | [`tests/test_milestone2.py`](tests/test_milestone2.py) |
| FID 195.9 and IS 9.25 on 100 held-out captions | Run [notebook 08](notebooks/08_quantitative_evaluation.ipynb) on a Colab GPU | [`results/milestone03_quantitative_results/metrics.csv`](results/milestone03_quantitative_results/metrics.csv) |
| CLIP alignment 0.314 and the 15-image review | Run [notebook 09](notebooks/09_qualitative_evaluation.ipynb) on Colab | [`results/milestone03_qualitative/`](results/milestone03_qualitative/) |
| Sensitivity study: 1,600 images, 10 settings | Run [notebook 10](notebooks/10_parameter_sensitivity.ipynb) on a CUDA GPU | [`results/milestone03_sensitivity/summary.csv`](results/milestone03_sensitivity/summary.csv) |
| Comparison of five variants, real-vs-real FID, prompt groups | `python project/scripts/comparative_evaluation.py analyze`, or run [notebook 11](notebooks/11_comparative_evaluation.ipynb) | [`results/milestone03_comparison/metrics.csv`](results/milestone03_comparison/metrics.csv) |
| Every Milestone 3 number in the draft report | `python -m pytest tests` | [`tests/test_milestone3.py`](tests/test_milestone3.py) |
| Demo images: 17 shots (new prompts, fixed seeds) | `python project/scripts/demo.py prepare`, or run [notebook 12](notebooks/12_live_demo.ipynb) | [`results/demo/samples.csv`](results/demo/samples.csv), [`tests/test_demo.py`](tests/test_demo.py) |
| Milestone 3 report PDF | `sh reports/build_reports.sh milestone03_report` | [`reports/milestone03_report.pdf`](reports/milestone03_report.pdf) |
| Milestone 2 report PDFs | `python reports/src/make_milestone02_figures.py` then `sh reports/build_reports.sh milestone02_report milestone02_samples_gallery milestone02_logs_summary` | [`reports/`](reports/) |
| Milestone 1 report PDFs | `python reports/src/make_baseline_gallery.py` then `sh reports/build_reports.sh` (macOS; needs pandoc and Google Chrome) | [`reports/`](reports/) |

Images generated on different GPUs or library versions can differ from the committed gallery even with the same seed.

## Folders

| Folder | Contents |
| --- | --- |
| `data/` | Dataset manifest (one row per pair with caption, split, source and license) and the 16 fixed baseline prompts |
| `notebooks/` | Milestone 1 notebooks (01–03: dataset, CLIP embeddings, baseline generation), Milestone 2 notebooks (04–07: baseline conditional generation, integration, guidance scale, samplers and noise schedules) Milestone 3 notebooks (08–11: FID/IS, qualitative alignment, parameter sensitivity, comparative evaluation) and the Milestone 4 live demo (12) |
| `project/` | Dataset preparation and checking scripts, caption choices, split assignments and review records; `project/scripts/noise_schedule_experiment.py` and its figure script for Milestone 2; `project/scripts/comparative_evaluation.py`, `comparison_metrics.py` and `comparison_figures.py` for Milestone 3; `project/scripts/demo.py` for the Milestone 4 demo |
| `presentation/` | Milestone 4 slides: `index.html` (offline HTML deck with speaker notes), `slides.pdf`, the slide images in `assets/` and `make_assets.py` |
| `reports/` | Milestone 1, 2 and 3 PDFs, the baseline comparison sheet and gallery, and the report sources and build script in `reports/src/` |
| `results/` | Milestone 2 logs and images: integration run (top level), `guidance_scale/` and `noise_schedule/` (per-image metrics, per-step diagnostics, summaries, figures and per-prompt galleries); Milestone 3 evaluation: `milestone03_quantitative_results/`, `milestone03_qualitative/`, `milestone03_sensitivity/` and `milestone03_comparison/` (images, prompts, seeds, hashes, features, metrics and figures); Milestone 4 demo images and their log in `demo/` |
| `tests/` | Checks that the Milestone 2 and 3 logs are complete and consistent, that the reported numbers follow from them, and that the saved demo images match their log |

## Milestone 1 results

| Part | Result |
| --- | --- |
| Dataset | 1,000 COCO 2017 image–caption pairs, 512 × 512, all 80 categories; 800 development / 100 validation / 100 evaluation, split by image |
| CLIP ViT-B/32 embeddings | 512-dimensional text and image embeddings; image→text top-1 of 30/32 (93.75%) on validation pairs |
| Stable Diffusion v1.5 baseline | 16 prompts generated; main subjects reliable, object counts, spatial relations and specific details weak |

The 16 baseline prompts come from the evaluation split. They were inspected only qualitatively with the default pretrained model, and no setting was chosen from them. From Milestone 2 on, settings are selected on validation prompts and the evaluation split is used once at the end.

## Milestone 2 results

| Part | Result |
| --- | --- |
| Integration | CLIP ViT-L/14 hidden states [1, 77, 768] passed to the U-Net through `prompt_embeds`; α = 1 is pixel-identical to the standard pipeline (20/20 prompts); lower α weakens the caption's effect |
| Baseline generation | 16 prompts, PNDM, 25 steps, guidance 7.5; main subjects reliable, counts and secondary objects weak |
| Guidance scale | Alignment rises from guidance 1 to 5 and is flat above; 5 and 15 do not differ clearly from 7.5, but higher guidance lowers variation between seeds. 7.5 stays the default |
| Samplers and noise schedule | DDIM, PNDM and DPM-Solver++ 2M agree at 25+ steps; DPM-Solver++ at 10 steps matches the PNDM-25 default 2.4× faster; DDPM needs 50+ steps; non-trained beta schedules hurt |
| Recommended for Milestone 3 | DPM-Solver++ 2M, 20–25 steps, trained noise schedule, guidance 7.5 |

All Milestone 2 settings were compared on validation prompts only.

## Milestone 3 results

| Part | Result |
| --- | --- |
| FID / IS (100 held-out captions) | FID 195.9; IS 9.25 ± 0.54 (real photos 9.88 ± 0.83). Two sets of 100 real photos give FID 198–211, so FID at this size mainly measures sample size; KID separates generated (6.0 × 10⁻³) from real (≈ 0) |
| Prompt-to-image alignment | Mean CLIP 0.314; failures are counts, relations, text and groups of people or animals. CLIP rates generated images above the real photos (0.315 vs 0.290) and does not catch count or relation errors |
| Parameter sensitivity | Guidance 7.5 beats 5 (+0.003 CLIP); 10 steps match 25 at 56% less time; DPM-Solver++ gives more variety than DDIM at the same alignment |
| Comparison of five variants | The chosen setting (DPM-Solver++ 2M, 25 steps, guidance 7.5) is at least as good as the Milestone 1 baseline (FID 196.5 vs 202.6, same CLIP); 10 steps match it 2.5× faster; guidance 3 is more realistic but less aligned; no guidance is worse on every metric |

The evaluation captions were used only in Milestone 3, to report results; no setting was chosen from them.

## Sources and licenses

Image sources and licenses are recorded in the manifest and in the [third-party notices](THIRD_PARTY_NOTICES.md). COCO annotations are CC BY 4.0; images keep their Flickr CC BY 2.0 or CC BY-SA 2.0 licenses. Stable Diffusion v1.5 is used under the CreativeML OpenRAIL-M license.
