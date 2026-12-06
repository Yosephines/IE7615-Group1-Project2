"""Milestone 3 comparative evaluation (owner: Murat Akca).

Five pipeline variants are compared on the same 100 held-out evaluation captions and the
same seeds (10001-10100) that Dario used for the FID/IS evaluation in notebook 08:

    pndm_25      Milestone 1 baseline: PNDM (pipeline default), 25 steps, guidance 7.5
    dpmpp_25     chosen setting: DPM-Solver++ 2M, 25 steps, guidance 7.5
    dpmpp_10     fast setting: DPM-Solver++ 2M, 10 steps, guidance 7.5
    dpmpp_25_g3  weaker text guidance: guidance 3
    dpmpp_25_g1  no classifier-free guidance: guidance 1

All settings were chosen earlier on validation captions (Milestone 2, notebook 10). The
numbers produced here are reported once and are not used to choose anything.

Commands (from the repository root):
    python project/scripts/comparative_evaluation.py run         # GPU or Apple MPS; resumes if interrupted
    python project/scripts/comparative_evaluation.py references  # downloads the validation/development COCO images
    python project/scripts/comparative_evaluation.py features    # CPU; Inception and CLIP features of every image set
    python project/scripts/comparative_evaluation.py analyze     # CPU; tables and figures from the committed features
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "milestone03_comparison"
IMAGES = OUT / "images"          # generated PNGs, committed
FEATURES = OUT / "features"      # Inception and CLIP features, committed
FIG = OUT / "figures"
QUANT = ROOT / "results" / "milestone03_quantitative_results"  # Dario's evaluation run (notebook 08)
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "raw" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
MANIFEST_SHA256 = "2056360ac34b3873d1be12f35cbbf7e5547f4780073e9f969ee69da32d7a0baa"
RESOLUTION = 512
BASELINE = "pndm_25"
CHOSEN = "dpmpp_25"
# Same DPM-Solver++ settings as notebook 08 (results/milestone03_quantitative_results/scheduler.json).
DPMPP = dict(algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint", use_karras_sigmas=False)


@dataclass(frozen=True)
class Variant:
    variant_id: str
    sampler: str
    steps: int
    guidance: float
    label: str
    role: str


VARIANTS = [
    Variant("pndm_25", "pndm", 25, 7.5, "PNDM, 25 steps, guidance 7.5", "Milestone 1 baseline"),
    Variant("dpmpp_25", "dpmpp_2m", 25, 7.5, "DPM-Solver++ 2M, 25 steps, guidance 7.5", "Chosen setting"),
    Variant("dpmpp_10", "dpmpp_2m", 10, 7.5, "DPM-Solver++ 2M, 10 steps, guidance 7.5", "Fast setting"),
    Variant("dpmpp_25_g3", "dpmpp_2m", 25, 3.0, "DPM-Solver++ 2M, 25 steps, guidance 3", "Weaker guidance"),
    Variant("dpmpp_25_g1", "dpmpp_2m", 25, 1.0, "DPM-Solver++ 2M, 25 steps, guidance 1", "No guidance"),
]
VARIANT_BY_ID = {v.variant_id: v for v in VARIANTS}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest() -> pd.DataFrame:
    path = ROOT / "data" / "manifest.csv"
    assert sha256_file(path) == MANIFEST_SHA256, "data/manifest.csv changed"
    return pd.read_csv(path).fillna("")


def evaluation_prompts() -> pd.DataFrame:
    """The 100 evaluation captions with Dario's prompt ids and seeds (notebook 08)."""
    samples = pd.read_csv(QUANT / "samples.csv")
    manifest = load_manifest().set_index("pair_id")
    rows = samples[["prompt_id", "pair_id", "prompt", "seed"]].copy()
    assert len(rows) == 100 and rows.prompt_id.is_unique
    assert (manifest.loc[rows.pair_id, "split"] == "evaluation").all()
    assert (manifest.loc[rows.pair_id, "caption"].to_numpy() == rows.prompt.to_numpy()).all()
    assert (rows.seed.to_numpy() == np.arange(10001, 10101)).all()
    rows["image_id"] = manifest.loc[rows.pair_id, "image_id"].to_numpy()
    rows["categories"] = manifest.loc[rows.pair_id, "categories"].to_numpy()
    return rows.reset_index(drop=True)


def image_path(variant_id: str, prompt_id: str, seed: int) -> Path:
    return IMAGES / variant_id / f"{prompt_id}_seed{seed}.png"


def protocol() -> dict:
    prompts = evaluation_prompts()
    proto = dict(
        purpose="Milestone 3 comparative evaluation on the held-out evaluation split; no setting is chosen from it.",
        model=MODEL, revision=REVISION, weights="fp16 safetensors variant, float16",
        clip_model=CLIP_MODEL, clip_revision=CLIP_REVISION,
        resolution=[RESOLUTION, RESOLUTION], negative_prompt="", text_weight=1.0, safety_checker=True,
        prompts="results/milestone03_quantitative_results/samples.csv (prompt_id, prompt, seed)",
        prompt_ids=prompts.prompt_id.tolist(), seeds=prompts.seed.tolist(),
        initial_noise="pipeline call with generator=torch.Generator('cpu').manual_seed(seed), as in notebook 08",
        dpmpp_settings=DPMPP, baseline=BASELINE, chosen=CHOSEN,
        variants=[asdict(v) for v in VARIANTS],
        fid="TorchMetrics/torch-fidelity Inception-v3 pool features (2048), antialias=True, float64 statistics, CPU",
        kid="polynomial kernel (degree 3), 100 subsets of 50 images, torch seed 42, reported x 1000",
        inception_score="logits_unbiased, 5 splits of 20, torch seed 42",
        clip="cosine between CLIP ViT-B/32 image and text embeddings (CPU)",
        safety_flags="flagged (black) outputs stay in FID/KID/IS, as in notebook 08; paired CLIP uses prompts valid in both variants",
        manifest_sha256=MANIFEST_SHA256,
    )
    proto["protocol_sha256"] = hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()
    return proto


# ----------------------------------------------------------------------------- generation (GPU / MPS)

def make_scheduler(base_config: dict, sampler: str):
    from diffusers import DPMSolverMultistepScheduler, PNDMScheduler
    if sampler == "pndm":
        return PNDMScheduler.from_config(base_config)
    return DPMSolverMultistepScheduler.from_config(base_config, **DPMPP)


def check_dpmpp_matches_notebook_08(config: dict):
    dario = json.loads((QUANT / "scheduler.json").read_text())
    ignore = {"_use_default_values", "_diffusers_version", "_class_name"}
    for key, value in dario.items():
        if key not in ignore:
            ours = config.get(key)
            same = (ours == value) or (isinstance(value, float) and isinstance(ours, float)
                                       and (np.isclose(ours, value) or (np.isinf(ours) and np.isinf(value))))
            assert same, f"scheduler setting {key}: {ours} != {value}"


def environment(device: str, base_config: dict) -> dict:
    import diffusers
    import torch
    import transformers
    chip = platform.processor()
    if platform.system() == "Darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    elif device == "cuda":
        chip = torch.cuda.get_device_name(0)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return dict(python=platform.python_version(), platform=platform.platform(), device=device, hardware=chip,
                torch=torch.__version__, diffusers=diffusers.__version__, transformers=transformers.__version__,
                dtype="float16", base_scheduler_config=base_config,
                scheduler_configs={s: dict(make_scheduler(base_config, s).config) for s in ("pndm", "dpmpp_2m")},
                git_commit_at_run=commit)


def run(device: str | None = None, only: list[str] | None = None):
    import torch
    from diffusers import StableDiffusionPipeline

    OUT.mkdir(parents=True, exist_ok=True)
    proto = protocol()
    proto_path = OUT / "protocol.json"
    if proto_path.exists():
        assert json.loads(proto_path.read_text())["protocol_sha256"] == proto["protocol_sha256"], \
            "protocol changed; move the old results away before rerunning"
    proto_path.write_text(json.dumps(proto, indent=2))
    prompts = evaluation_prompts()

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    assert device in ("cuda", "mps"), "A CUDA GPU or Apple MPS device is required."
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float16,
                                                   variant="fp16", use_safetensors=True).to(device)
    pipe.set_progress_bar_config(disable=True)
    assert pipe.safety_checker is not None
    base_config = dict(pipe.scheduler.config)
    check_dpmpp_matches_notebook_08(dict(make_scheduler(base_config, "dpmpp_2m").config))
    (OUT / "environment.json").write_text(json.dumps(environment(device, base_config), indent=2, default=str))

    def sync():
        torch.cuda.synchronize() if device == "cuda" else torch.mps.synchronize()

    log_path = OUT / "samples.csv"
    records = pd.read_csv(log_path).to_dict("records") if log_path.exists() else []
    records = [r for r in records if (ROOT / r["image_path"]).exists()
               and sha256_file(ROOT / r["image_path"]) == r["image_sha256"]]
    done = {(r["variant_id"], r["prompt_id"]) for r in records}
    todo = [v for v in VARIANTS if only is None or v.variant_id in only]
    for variant in todo:
        (IMAGES / variant.variant_id).mkdir(parents=True, exist_ok=True)
        pipe.scheduler = make_scheduler(base_config, variant.sampler)
        for row in prompts.itertuples(index=False):
            if (variant.variant_id, row.prompt_id) in done:
                continue
            sync()
            start = time.perf_counter()
            with torch.inference_mode():
                result = pipe(row.prompt, negative_prompt="", height=RESOLUTION, width=RESOLUTION,
                              num_inference_steps=variant.steps, guidance_scale=variant.guidance,
                              generator=torch.Generator("cpu").manual_seed(int(row.seed)))
            sync()
            seconds = time.perf_counter() - start
            image = result.images[0]
            path = image_path(variant.variant_id, row.prompt_id, row.seed)
            image.save(path)
            pixels = np.asarray(image)
            assert pixels.shape == (RESOLUTION, RESOLUTION, 3)
            records.append(dict(variant_id=variant.variant_id, prompt_id=row.prompt_id, pair_id=row.pair_id,
                                prompt=row.prompt, seed=int(row.seed), sampler=variant.sampler, steps=variant.steps,
                                guidance=variant.guidance, image_path=path.relative_to(ROOT).as_posix(),
                                image_sha256=sha256_file(path), safety_flag=bool(result.nsfw_content_detected[0]),
                                all_black=bool(pixels.max() == 0), seconds=seconds, device=device))
            pd.DataFrame(records).to_csv(log_path, index=False)
        n = sum(r["variant_id"] == variant.variant_id for r in records)
        print(f"{variant.variant_id}: {n} images", flush=True)
    order = {v.variant_id: i for i, v in enumerate(VARIANTS)}
    table = pd.DataFrame(records)
    table = table.sort_values(["variant_id", "prompt_id"], key=lambda s: s.map(order) if s.name == "variant_id" else s)
    table.to_csv(log_path, index=False)


# ----------------------------------------------------------------------------- real reference images

def reference_sets() -> dict[str, pd.DataFrame]:
    """Real image sets: the 100 evaluation images (Dario's padded copies) and the
    validation (100) and development (800) images, which give the FID of real vs real."""
    manifest = load_manifest()
    prompts = evaluation_prompts()
    ref_files = pd.read_csv(QUANT / "reference_files.csv").set_index("prompt_id")
    real_eval = prompts[["prompt_id", "pair_id", "prompt", "image_id"]].copy()
    real_eval["path"] = [(QUANT / ref_files.loc[p, "reference_path"]).relative_to(ROOT).as_posix()
                         for p in real_eval.prompt_id]
    real_eval["sha256"] = ref_files.loc[real_eval.prompt_id, "reference_sha256"].to_numpy()
    sets = {"real_eval": real_eval}
    for split in ("validation", "development"):
        part = manifest.loc[manifest.split.eq(split)].sort_values("pair_id").reset_index(drop=True)
        sets[f"real_{split[:3]}"] = pd.DataFrame(dict(
            prompt_id=part.pair_id, pair_id=part.pair_id, prompt=part.caption, image_id=part.image_id,
            path=part.image_path, sha256=part.image_sha256, source_pixel_sha256=part.source_pixel_sha256,
            download_url=part.download_url))
    return sets


CROP_DIR = ROOT / "data" / "processed" / "center_crop"  # local only, like data/processed/images


def crop_path(image_id: int) -> Path:
    return CROP_DIR / f"{int(image_id):012d}.png"


def download_references(workers: int = 8):
    """Downloads the evaluation, validation and development COCO photos. Validation and development
    photos are padded like notebook 08 does (gray bars, the team's preprocessing); all photos are also
    saved as a centre crop for the preprocessing check. Files stay local (data/processed is not
    versioned); only their features are committed."""
    from concurrent.futures import ThreadPoolExecutor
    from urllib.request import urlopen

    manifest = load_manifest()
    rows = manifest.loc[manifest.split.isin(["evaluation", "validation", "development"])].itertuples(index=False)

    def fetch(row):
        target = ROOT / row.image_path
        crop = crop_path(row.image_id)
        if crop.exists() and (target.exists() or row.split == "evaluation"):
            return "cached"
        for attempt in range(5):
            try:
                with urlopen(row.download_url, timeout=60) as response:
                    data = response.read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        with Image.open(io.BytesIO(data)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        pixel_hash = hashlib.sha256(f"{width}x{height}:".encode() + image.tobytes()).hexdigest()
        assert pixel_hash == row.source_pixel_sha256, f"source image changed: {row.pair_id}"
        if row.split != "evaluation" and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            ImageOps.pad(image, (RESOLUTION, RESOLUTION), method=Image.Resampling.LANCZOS,
                         color=(127, 127, 127)).save(target)
            assert sha256_file(target) == row.image_sha256, f"padded image differs from the manifest: {row.pair_id}"
        crop.parent.mkdir(parents=True, exist_ok=True)
        ImageOps.fit(image, (RESOLUTION, RESOLUTION), method=Image.Resampling.LANCZOS).save(crop)
        return "downloaded"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        status = list(pool.map(fetch, list(rows)))
    print({s: status.count(s) for s in set(status)})


# ----------------------------------------------------------------------------- command line

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "references", "features", "analyze"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--only", nargs="*", default=None, help="variant ids to generate")
    args = parser.parse_args()
    if args.command == "run":
        run(args.device, args.only)
    elif args.command == "references":
        download_references()
    elif args.command == "features":
        import comparison_metrics
        comparison_metrics.extract_all()
    else:
        import comparison_metrics
        comparison_metrics.analyze()


if __name__ == "__main__":
    main()
