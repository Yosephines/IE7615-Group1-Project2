"""Milestone 2 noise-schedule and sampler experiment (owner: Murat Akca).

Stable Diffusion v1.5 stays frozen. Text enters through the team's explicit
integration path (CLIP hidden states of the caption and of the empty prompt,
full text weight). Only the sampler, the number of steps and the noise
schedule change. Guidance stays at 7.5.

Commands (from the repository root):
    python project/scripts/noise_schedule_experiment.py run       # GPU or Apple MPS; resumes if interrupted
    python project/scripts/noise_schedule_experiment.py analyze   # CPU only; rebuilds tables and figures from committed files
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "noise_schedule"
CACHE = OUT / "cache"  # full-size PNGs, final latents and CLIP features; not versioned
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "raw" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SEEDS = (1001, 2001, 3001)
GUIDANCE = 7.5
RESOLUTION = 512
REFERENCE = "ddim_100"
BASELINE = "pndm_25"  # the pipeline default used by every other Milestone 2 experiment
# Fixed before generation: the two prompts already shown in the guidance-scale examples.
DISPLAY_PROMPTS = ("v001", "v047")
SAMPLER_NAMES = {"ddpm": "DDPM", "ddim": "DDIM", "pndm": "PNDM", "dpmpp_2m": "DPM-Solver++ 2M"}


@dataclass(frozen=True)
class Config:
    config_id: str
    experiment: str  # reference | sampler_steps | schedule
    sampler: str
    steps: int
    overrides: tuple = ()
    label: str = ""


def build_configs() -> list[Config]:
    configs = [Config(REFERENCE, "reference", "ddim", 100, label="DDIM, 100 steps (reference)")]
    for sampler in SAMPLER_NAMES:
        for steps in (10, 25, 50):
            configs.append(Config(f"{sampler}_{steps}", "sampler_steps", sampler, steps,
                                  label=f"{SAMPLER_NAMES[sampler]}, {steps} steps"))
    configs += [
        Config("dpmpp_2m_25_karras", "schedule", "dpmpp_2m", 25, (("use_karras_sigmas", True),),
               "DPM-Solver++ 2M, 25 steps, Karras sigmas"),
        Config("ddim_25_trailing", "schedule", "ddim", 25, (("timestep_spacing", "trailing"),),
               "DDIM, 25 steps, trailing timesteps"),
        Config("ddim_25_linear", "schedule", "ddim", 25,
               (("beta_schedule", "linear"), ("beta_start", 1e-4), ("beta_end", 0.02)),
               "DDIM, 25 steps, linear betas (not the training schedule)"),
        Config("ddim_25_cosine", "schedule", "ddim", 25, (("beta_schedule", "squaredcos_cap_v2"),),
               "DDIM, 25 steps, cosine betas (not the training schedule)"),
    ]
    return configs


CONFIGS = build_configs()
CONFIG_BY_ID = {c.config_id: c for c in CONFIGS}


def scheduler_class(sampler: str):
    from diffusers import DDIMScheduler, DDPMScheduler, DPMSolverMultistepScheduler, PNDMScheduler
    return {"ddpm": DDPMScheduler, "ddim": DDIMScheduler, "pndm": PNDMScheduler,
            "dpmpp_2m": DPMSolverMultistepScheduler}[sampler]


def make_scheduler(base_config, config: Config):
    return scheduler_class(config.sampler).from_config(base_config, **dict(config.overrides))


def load_prompts() -> pd.DataFrame:
    """The 16 validation prompts of the guidance-scale sweep (same positions and ids)."""
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    validation = manifest.loc[manifest.split.eq("validation")].sort_values("pair_id").reset_index(drop=True)
    assert len(validation) == 100
    positions = np.linspace(0, 99, 16).round().astype(int)
    rows = validation.loc[positions, ["pair_id", "caption"]].rename(columns={"caption": "prompt"})
    rows.insert(0, "prompt_id", [f"v{i + 1:03d}" for i in positions])
    return rows.reset_index(drop=True)


def image_key(prompt_id: str, seed: int, config_id: str) -> str:
    return f"{prompt_id}_s{seed}_{config_id}"


def protocol() -> dict:
    prompts = load_prompts()
    proto = dict(
        model=MODEL, revision=REVISION, clip_model=CLIP_MODEL, clip_revision=CLIP_REVISION,
        seeds=list(SEEDS), guidance_scale=GUIDANCE, resolution=[RESOLUTION, RESOLUTION],
        text_weight=1.0, negative_prompt="", reference=REFERENCE, baseline=BASELINE,
        display_prompts=list(DISPLAY_PROMPTS),
        prompts=prompts.to_dict("records"),
        configs=[dict(config_id=c.config_id, experiment=c.experiment, sampler=c.sampler, steps=c.steps,
                      overrides=dict(c.overrides), label=c.label) for c in CONFIGS],
        initial_noise="torch.randn((1,4,64,64)) from a CPU generator seeded with the image seed, cast to float16",
        step_noise="DDPM only: per-image CPU generators seeded with the image seed",
        manifest_sha256=hashlib.sha256((ROOT / "data" / "manifest.csv").read_bytes()).hexdigest(),
        evaluation_split_used=False, training_performed=False,
    )
    proto["protocol_sha256"] = hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()
    return proto


# ----------------------------------------------------------------------------- generation (GPU / MPS)

class Runner:
    def __init__(self, device: str | None = None):
        import torch
        from diffusers import StableDiffusionPipeline
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
        assert device in ("cuda", "mps"), "A CUDA GPU or Apple MPS device is required."
        self.device = device
        torch.manual_seed(0)
        pipe = StableDiffusionPipeline.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float16,
                                                       variant="fp16", use_safetensors=True).to(device)
        pipe.set_progress_bar_config(disable=True)
        for module in (pipe.text_encoder, pipe.unet, pipe.vae):
            module.eval()
            module.requires_grad_(False)
        assert pipe.safety_checker is not None
        self.pipe = pipe
        self.base_scheduler = dict(pipe.scheduler.config)
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION, use_fast=False)
        self.clip = CLIPModel.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION).to(device).eval()
        self.clip.requires_grad_(False)
        self.empty = self.encode("")

    # -- helpers
    def sync(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        else:
            self.torch.mps.synchronize()

    def reset_memory(self):
        if self.device == "cuda":
            self.torch.cuda.reset_peak_memory_stats()
        else:
            self.torch.mps.empty_cache()

    def memory_mib(self) -> float:
        # CUDA: peak allocated. MPS: driver-allocated memory after the batch (cache emptied before it).
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated() / 2**20
        return self.torch.mps.driver_allocated_memory() / 2**20

    def encode(self, text: str):
        torch, pipe = self.torch, self.pipe
        with torch.inference_mode():
            tokens = pipe.tokenizer(text, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                                    truncation=True, return_tensors="pt")
            mask = None
            if getattr(pipe.text_encoder.config, "use_attention_mask", False):
                mask = tokens.attention_mask.to(self.device)
            return pipe.text_encoder(tokens.input_ids.to(self.device), attention_mask=mask)[0]

    def check_integration(self, prompt: str):
        """The explicit text path must equal the standard pipeline encoder."""
        cond, uncond = self.pipe.encode_prompt(prompt, self.device, 1, True, negative_prompt="")
        assert self.torch.equal(cond, self.encode(prompt))
        assert self.torch.equal(uncond, self.empty)

    def initial_noise(self, seed: int):
        g = self.torch.Generator("cpu").manual_seed(seed)
        return self.torch.randn((1, 4, 64, 64), generator=g, dtype=self.torch.float32).to(self.torch.float16)

    def clip_measure(self, images, prompt):
        torch = self.torch
        with torch.inference_mode():
            inputs = self.processor(text=[prompt], images=images, padding=True, return_tensors="pt").to(self.device)
            image_out = self.clip.get_image_features(pixel_values=inputs.pixel_values)
            text_out = self.clip.get_text_features(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask)
            # Transformers 5 returns an output object whose pooler_output holds the projected features.
            image_out = getattr(image_out, "pooler_output", image_out)
            text_out = getattr(text_out, "pooler_output", text_out)
            iv = torch.nn.functional.normalize(image_out, dim=-1)
            tv = torch.nn.functional.normalize(text_out, dim=-1)
        return (iv @ tv.T).flatten().cpu().numpy(), iv.cpu().numpy()

    # -- one batch: one prompt, one configuration, all seeds
    def generate(self, config: Config, prompt: str, seeds=SEEDS):
        torch, pipe = self.torch, self.pipe
        pipe.scheduler = make_scheduler(self.base_scheduler, config)
        n = len(seeds)
        noise_cpu = torch.cat([self.initial_noise(s) for s in seeds])
        noise_hashes = [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in noise_cpu]
        generators = [torch.Generator("cpu").manual_seed(s) for s in seeds]
        embeds = self.encode(prompt)
        trajectory = []

        def on_step(_pipe, _i, t, kwargs):
            trajectory.append((int(t), kwargs["latents"].detach().float().cpu().numpy()))
            return kwargs

        self.reset_memory()
        self.sync()
        start = time.perf_counter()
        with torch.inference_mode():
            latents = pipe(prompt_embeds=embeds.repeat(n, 1, 1), negative_prompt_embeds=self.empty.repeat(n, 1, 1),
                           latents=noise_cpu.to(self.device), generator=generators,
                           num_inference_steps=config.steps, guidance_scale=GUIDANCE,
                           height=RESOLUTION, width=RESOLUTION, output_type="latent",
                           callback_on_step_end=on_step).images
            self.sync()
            denoise_seconds = time.perf_counter() - start
            decoded = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
            decoded, nsfw = pipe.run_safety_checker(decoded, self.device, embeds.dtype)
            images = pipe.image_processor.postprocess(decoded, output_type="pil",
                                                      do_denormalize=[not flag for flag in nsfw])
            self.sync()
        total_seconds = time.perf_counter() - start
        memory = self.memory_mib()
        final = latents.float().cpu().numpy()
        assert np.allclose(trajectory[-1][1], final)
        scores, features = self.clip_measure(images, prompt)
        return dict(images=images, final_latents=final, trajectory=trajectory, nsfw=list(nsfw),
                    scores=scores, features=features, noise_hashes=noise_hashes,
                    denoise_seconds=denoise_seconds, total_seconds=total_seconds, memory_mib=memory,
                    unet_calls=len(trajectory))


def step_rows(config_id, prompt_id, seeds, trajectory):
    """Sampler diagnostics: how far each intermediate latent is from that image's final latent."""
    final = trajectory[-1][1]
    rows = []
    n = len(trajectory)
    for k, (t, lat) in enumerate(trajectory):
        for i, seed in enumerate(seeds):
            rows.append(dict(config_id=config_id, prompt_id=prompt_id, seed=seed, step=k + 1, steps_total=n,
                             timestep=t, progress=(k + 1) / n,
                             rel_distance_to_final=float(np.linalg.norm(lat[i] - final[i]) / np.linalg.norm(final[i])),
                             latent_std=float(lat[i].std())))
    return rows


def environment(runner: Runner) -> dict:
    import diffusers
    import torch
    import transformers
    chip = platform.processor()
    if platform.system() == "Darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    elif runner.device == "cuda":
        chip = torch.cuda.get_device_name(0)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return dict(python=platform.python_version(), platform=platform.platform(), device=runner.device, hardware=chip,
                torch=torch.__version__, diffusers=diffusers.__version__, transformers=transformers.__version__,
                dtype="float16", safety_checker=True, base_scheduler_config=runner.base_scheduler,
                scheduler_configs={c.config_id: dict(make_scheduler(runner.base_scheduler, c).config) for c in CONFIGS},
                git_commit_at_run=commit)


def run(device: str | None = None):
    proto = protocol()
    (CACHE / "images").mkdir(parents=True, exist_ok=True)
    (CACHE / "latents").mkdir(parents=True, exist_ok=True)
    (CACHE / "features").mkdir(parents=True, exist_ok=True)
    proto_path = OUT / "protocol.json"
    if proto_path.exists():
        assert json.loads(proto_path.read_text())["protocol_sha256"] == proto["protocol_sha256"], \
            "protocol changed; move the old results away before rerunning"
    proto_path.write_text(json.dumps(proto, indent=2))
    prompts = load_prompts()
    prompts.to_csv(OUT / "prompts.csv", index=False)

    runner = Runner(device)
    runner.check_integration(prompts.prompt.iloc[0])
    (OUT / "environment.json").write_text(json.dumps(environment(runner), indent=2, default=str))

    log_path, diag_path = OUT / "run_metrics.csv", OUT / "step_diagnostics.csv"
    records = pd.read_csv(log_path).to_dict("records") if log_path.exists() else []
    diags = pd.read_csv(diag_path).to_dict("records") if diag_path.exists() else []

    def cached(r):
        key = image_key(r["prompt_id"], r["seed"], r["config_id"])
        return all((CACHE / d / f"{key}.{ext}").exists() for d, ext in
                   (("images", "png"), ("latents", "npy"), ("features", "npy")))

    kept = [r for r in records if cached(r)]
    if len(kept) != len(records):
        print(f"{len(records) - len(kept)} logged images have no local cache; they will be regenerated.")
    done = {(r["prompt_id"], r["config_id"]) for r in kept}
    records = kept
    diags = [d for d in diags if (d["prompt_id"], d["config_id"]) in done]

    total = len(prompts) * len(CONFIGS)
    order = [CONFIG_BY_ID[REFERENCE]] + [c for c in CONFIGS if c.config_id != REFERENCE]
    for row in prompts.itertuples(index=False):
        for config in order:
            if (row.prompt_id, config.config_id) not in done:
                out = runner.generate(config, row.prompt)
                for i, seed in enumerate(SEEDS):
                    key = image_key(row.prompt_id, seed, config.config_id)
                    path = CACHE / "images" / f"{key}.png"
                    out["images"][i].save(path)
                    np.save(CACHE / "latents" / f"{key}.npy", out["final_latents"][i])
                    np.save(CACHE / "features" / f"{key}.npy", out["features"][i])
                    pixels = np.asarray(out["images"][i])
                    assert pixels.shape == (RESOLUTION, RESOLUTION, 3) and np.isfinite(out["scores"][i])
                    records.append(dict(
                        experiment=config.experiment, config_id=config.config_id, sampler=config.sampler,
                        steps=config.steps, prompt_id=row.prompt_id, pair_id=row.pair_id, prompt=row.prompt,
                        seed=seed, guidance_scale=GUIDANCE, unet_calls=out["unet_calls"],
                        clip_cosine=float(out["scores"][i]), safety_flag=bool(out["nsfw"][i]),
                        pixel_std=float(pixels.std()), blank=bool(pixels.std() < 1.0),
                        batch_denoise_seconds=out["denoise_seconds"], batch_total_seconds=out["total_seconds"],
                        seconds_per_image=out["total_seconds"] / len(SEEDS), memory_mib=out["memory_mib"],
                        noise_sha256=out["noise_hashes"][i],
                        image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        protocol_sha256=proto["protocol_sha256"]))
                diags += step_rows(config.config_id, row.prompt_id, SEEDS, out["trajectory"])
                done.add((row.prompt_id, config.config_id))
                pd.DataFrame(records).to_csv(log_path, index=False)
                pd.DataFrame(diags).to_csv(diag_path, index=False)
                print(f"[{len(done)}/{total}] {row.prompt_id} {config.config_id}: "
                      f"{out['total_seconds'] / len(SEEDS):.1f} s/image, CLIP {out['scores'].mean():.3f}", flush=True)
    add_reference_distances(log_path)
    pack_features()
    verify(runner)


def add_reference_distances(log_path=None):
    """Distance of each final latent and image to the DDIM-100 reference for the same prompt and seed."""
    log_path = log_path or OUT / "run_metrics.csv"
    logs = pd.read_csv(log_path)
    rmse, cosine = [], []
    for r in logs.itertuples(index=False):
        key = image_key(r.prompt_id, r.seed, r.config_id)
        ref = image_key(r.prompt_id, r.seed, REFERENCE)
        a, b = np.load(CACHE / "latents" / f"{key}.npy"), np.load(CACHE / "latents" / f"{ref}.npy")
        fa, fb = np.load(CACHE / "features" / f"{key}.npy"), np.load(CACHE / "features" / f"{ref}.npy")
        rmse.append(float(np.sqrt(np.mean((a - b) ** 2))))
        cosine.append(float(np.dot(fa, fb)))
    logs["ref_latent_rmse"] = rmse
    logs["ref_image_cosine"] = cosine
    logs.to_csv(log_path, index=False)


def pack_features():
    logs = pd.read_csv(OUT / "run_metrics.csv")
    keys = [image_key(r.prompt_id, r.seed, r.config_id) for r in logs.itertuples(index=False)]
    feats = np.stack([np.load(CACHE / "features" / f"{k}.npy") for k in keys]).astype(np.float32)
    np.savez_compressed(OUT / "clip_image_features.npz", keys=np.array(keys), features=feats)


def verify(runner: Runner):
    logs = pd.read_csv(OUT / "run_metrics.csv")
    prompts = load_prompts()
    expected = len(prompts) * len(SEEDS) * len(CONFIGS)
    assert len(logs) == expected, (len(logs), expected)
    assert not logs.duplicated(["config_id", "prompt_id", "seed"]).any()
    assert logs.groupby(["prompt_id", "seed"]).noise_sha256.nunique().eq(1).all()
    for r in logs.itertuples(index=False):
        path = CACHE / "images" / f"{image_key(r.prompt_id, r.seed, r.config_id)}.png"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r.image_sha256
    # Repeatability: regenerate one batch and compare the saved files.
    row = prompts.iloc[0]
    repeat = runner.generate(CONFIG_BY_ID[BASELINE], row.prompt)
    first = logs.loc[logs.config_id.eq(BASELINE) & logs.prompt_id.eq(row.prompt_id)].sort_values("seed")
    max_diff = 0
    identical = True
    for i, rec in enumerate(first.itertuples(index=False)):
        with Image.open(CACHE / "images" / f"{image_key(rec.prompt_id, rec.seed, rec.config_id)}.png") as im:
            old = np.asarray(im, dtype=np.int16)
        new = np.asarray(repeat["images"][i], dtype=np.int16)
        max_diff = max(max_diff, int(np.abs(old - new).max()))
        identical &= bool((old == new).all())
    result = dict(expected_images=expected, completed_images=len(logs),
                  safety_flags=int(logs.safety_flag.sum()), blank_images=int(logs.blank.sum()),
                  all_hashes_verified=True, matched_initial_noise=True,
                  repeat_check=dict(config_id=BASELINE, prompt_id=row.prompt_id, identical=identical,
                                    max_abs_pixel_difference=max_diff),
                  evaluation_split_used=False, training_performed=False)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


# ----------------------------------------------------------------------------- analysis (CPU only)

def load_results():
    logs = pd.read_csv(OUT / "run_metrics.csv")
    packed = np.load(OUT / "clip_image_features.npz")
    features = dict(zip(packed["keys"].tolist(), packed["features"]))
    diags = pd.read_csv(OUT / "step_diagnostics.csv")
    return logs, features, diags


def valid(logs: pd.DataFrame) -> pd.DataFrame:
    return logs.loc[~logs.safety_flag.astype(bool) & ~logs.blank.astype(bool)]


def diversity(group: pd.DataFrame, features: dict) -> float:
    """Mean pairwise CLIP image-feature distance (1 - cosine) between seeds of the same prompt."""
    distances = []
    for _, g in group.groupby("prompt_id"):
        vecs = [features[image_key(r.prompt_id, r.seed, r.config_id)] for r in g.itertuples(index=False)]
        distances += [float(1 - np.dot(a, b)) for a, b in itertools.combinations(vecs, 2)]
    return float(np.mean(distances)) if distances else float("nan")


def summarize(logs: pd.DataFrame, features: dict) -> pd.DataFrame:
    good = valid(logs)
    rows = []
    for config in CONFIGS:
        all_rows = logs.loc[logs.config_id.eq(config.config_id)]
        g = good.loc[good.config_id.eq(config.config_id)]
        if all_rows.empty:
            continue
        batches = all_rows.drop_duplicates(["prompt_id"])
        rows.append(dict(
            config_id=config.config_id, experiment=config.experiment, label=config.label, sampler=config.sampler,
            steps=config.steps, unet_calls=int(all_rows.unet_calls.iloc[0]), images=len(all_rows),
            excluded=len(all_rows) - len(g), mean_clip=g.clip_cosine.mean(), diversity=diversity(g, features),
            ref_latent_rmse=g.ref_latent_rmse.mean(), ref_image_cosine=g.ref_image_cosine.mean(),
            seconds_per_image=batches.seconds_per_image.mean(),
            denoise_seconds_per_image=(batches.batch_denoise_seconds / len(SEEDS)).mean(),
            memory_mib=batches.memory_mib.max()))
    return pd.DataFrame(rows)


def paired_vs_baseline(logs: pd.DataFrame, baseline: str = BASELINE, n_boot: int = 10000) -> pd.DataFrame:
    """Per-prompt mean CLIP difference to the baseline, with a 95% bootstrap interval over prompts."""
    good = valid(logs)
    wide = good.pivot(index=["prompt_id", "seed"], columns="config_id", values="clip_cosine")
    rng = np.random.default_rng(42)
    rows = []
    for config in CONFIGS:
        if config.config_id not in wide.columns:
            continue
        diff = (wide[config.config_id] - wide[baseline]).dropna().groupby("prompt_id").mean().to_numpy()
        boot = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
        rows.append(dict(config_id=config.config_id, prompts=len(diff), mean_clip_difference=diff.mean(),
                         ci_low=np.quantile(boot, 0.025), ci_high=np.quantile(boot, 0.975)))
    return pd.DataFrame(rows)


def convergence_curves(diags: pd.DataFrame) -> pd.DataFrame:
    return (diags.groupby(["config_id", "step", "steps_total"], as_index=False)
            .agg(progress=("progress", "first"), timestep=("timestep", "first"),
                 rel_distance_to_final=("rel_distance_to_final", "mean"), latent_std=("latent_std", "mean")))


def schedule_curves() -> pd.DataFrame:
    """Cumulative signal level alpha_bar(t) for the trained and the swapped beta schedules (CPU only)."""
    from diffusers import DDIMScheduler
    base = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")
    variants = {"scaled_linear (trained)": {}, "linear": dict(beta_schedule="linear", beta_start=1e-4, beta_end=0.02),
                "cosine": dict(beta_schedule="squaredcos_cap_v2")}
    rows = []
    for name, extra in variants.items():
        ab = DDIMScheduler(**{**base, **extra}).alphas_cumprod.numpy()
        for t, a in enumerate(ab):
            rows.append(dict(schedule=name, timestep=t, alpha_bar=float(a),
                             log_snr=float(np.log(a / (1 - a)))))
    return pd.DataFrame(rows)


def analyze():
    logs, features, diags = load_results()
    summary = summarize(logs, features)
    summary.to_csv(OUT / "summary.csv", index=False)
    paired = paired_vs_baseline(logs)
    paired.to_csv(OUT / "paired_vs_pndm25.csv", index=False)
    convergence_curves(diags).to_csv(OUT / "convergence_curves.csv", index=False)
    from make_noise_schedule_figures import make_all  # noqa: E402  (same folder)
    make_all(logs, summary, paired, diags)
    return summary, paired


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "analyze"])
    parser.add_argument("--device", choices=["cuda", "mps"], default=None)
    args = parser.parse_args()
    if args.command == "run":
        run(args.device)
    analyze()
