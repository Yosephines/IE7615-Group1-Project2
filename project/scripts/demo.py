"""Milestone 4 live demo (owner: Murat Akca).

Generates images from new prompts with the team's text-to-image pipeline:

    caption -> frozen CLIP ViT-L/14 text Transformer -> explicit conditioning
    h_a = h_empty + a * (h_caption - h_empty) (Milestone 2, notebook 05)
    -> Stable Diffusion v1.5 U-Net with DPM-Solver++ 2M -> VAE -> 512 x 512 image

The default is the setting chosen on validation captions: DPM-Solver++ 2M, 25 steps,
guidance 7.5, full text weight (a = 1). Ten steps is the fast preview setting.

Every demo "shot" is fully specified (prompt, seed, steps, guidance, text weight), and the
same shots are pre-generated and committed in results/demo/. If the model cannot be loaded
during the presentation, the notebook shows those saved images instead, so the demo also
works offline and without a GPU.

Commands (from the repository root):
    python project/scripts/demo.py prepare            # generate every shot (Apple MPS or CUDA), about 4 minutes
    python project/scripts/demo.py generate "a prompt" [--seed 2026] [--steps 25] [--guidance 7.5] [--weight 1.0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import textwrap
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

# Two harmless library notices that would otherwise print local file paths in the notebook.
warnings.filterwarnings("ignore", message="IProgress not found")
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "demo"
IMAGES = OUT / "images"
LIVE = OUT / "live"  # images generated during a presentation; not committed

os.environ.setdefault("HF_HOME", str(ROOT / "data" / "raw" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
SNAPSHOT = (Path(os.environ["HF_HOME"]) / "hub" / "models--stable-diffusion-v1-5--stable-diffusion-v1-5"
            / "snapshots" / REVISION)
if (SNAPSHOT / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # weights are on disk: never touch the network

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comparative_evaluation import DPMPP  # noqa: E402  (same DPM-Solver++ settings as notebooks 08 and 11)

CHOSEN = dict(steps=25, guidance=7.5, text_weight=1.0)
PREVIEW_STEPS = 10
SEED = 2026  # one seed fixed before any demo image was generated; seeds 2027-2029 only for the seed row


@dataclass(frozen=True)
class Shot:
    shot_id: str
    group: str
    prompt: str
    seed: int = SEED
    steps: int = 25
    guidance: float = 7.5
    text_weight: float = 1.0

    @property
    def label(self) -> str:
        parts = [f"seed {self.seed}", f"{self.steps} steps", f"guidance {self.guidance:g}"]
        if self.text_weight != 1.0:
            parts.append(f"text weight {self.text_weight:g}")
        return ", ".join(parts)


FOX = "A red fox sitting on a wooden bench in a snowy park"
RAMEN = "A bowl of ramen with chopsticks on a wooden table"
LIGHTHOUSE = "A lighthouse on a rocky cliff at sunset"
APPLES = "Exactly five red apples on a white plate"
CUBE = "A blue cube on top of a red ball"
SIGN = "A shop window with a sign that says OPEN"

# New prompts written for the demo; none is a caption of the project dataset (checked in tests).
SHOTS = [
    # 1. a new prompt with the chosen setting, and the fast preview of the same image
    Shot("fox_final", "chosen", FOX),
    Shot("fox_preview", "preview", FOX, steps=PREVIEW_STEPS),
    # 2. the seed changes the composition, not the content
    *[Shot(f"fox_seed{s}", "seeds", FOX, seed=s) for s in (2027, 2028, 2029)],
    # 3. classifier-free guidance scale
    *[Shot(f"ramen_g{g:g}", "guidance", RAMEN, guidance=g) for g in (1.0, 3.0, 7.5)],
    # 4. the team's explicit conditioning control (text weight a)
    *[Shot(f"lighthouse_w{w:g}", "text_weight", LIGHTHOUSE, text_weight=w) for w in (0.0, 0.5, 1.0)],
    # 5. the failure types found in Milestone 3: counts, spatial relations, written text (two seeds each)
    *[Shot(f"{name}_seed{s}", "failures", prompt, seed=s)
      for name, prompt in (("apples", APPLES), ("cube", CUBE), ("sign", SIGN)) for s in (2026, 2027)],
]
SHOT_BY_ID = {s.shot_id: s for s in SHOTS}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def quiet():
    """Hide loading bars and library notices so the demo output shows only the images."""
    import warnings
    import diffusers
    import huggingface_hub
    import transformers
    warnings.filterwarnings("ignore")
    diffusers.utils.logging.set_verbosity_error()
    diffusers.utils.logging.disable_progress_bar()
    transformers.utils.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    huggingface_hub.utils.logging.set_verbosity_error()
    huggingface_hub.utils.disable_progress_bars()


def load_pipeline(device: str | None = None):
    """Frozen Stable Diffusion v1.5 (pinned revision) with the DPM-Solver++ 2M scheduler."""
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    quiet()
    device = device or pick_device()
    dtype = torch.float32 if device == "cpu" else torch.float16  # float16 needs a GPU or Apple MPS
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, revision=REVISION, dtype=dtype,
                                                   variant="fp16", use_safetensors=True).to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, **DPMPP)
    pipe.set_progress_bar_config(disable=True)
    assert pipe.safety_checker is not None, "the safety checker stays on in the demo"
    return pipe


def encode(pipe, text: str):
    """Token states [1, 77, 768] of the frozen CLIP ViT-L/14 text Transformer (notebook 05)."""
    import torch
    tokens = pipe.tokenizer([text], padding="max_length", max_length=pipe.tokenizer.model_max_length,
                            truncation=True, return_tensors="pt")
    mask = None
    if getattr(pipe.text_encoder.config, "use_attention_mask", False):
        mask = tokens.attention_mask.to(pipe.device)
    with torch.inference_mode():
        return pipe.text_encoder(tokens.input_ids.to(pipe.device), attention_mask=mask)[0]


@dataclass
class Result:
    image: "Image.Image"  # noqa: F821
    seconds: float | None
    safety_flag: bool
    source: str  # "live" or "saved"


def generate(pipe, prompt: str, seed: int = SEED, steps: int = 25, guidance: float = 7.5,
             text_weight: float = 1.0) -> Result:
    """One image through the explicit conditioning path. At text weight 1 this is the same
    computation as the standard pipeline call with an empty negative prompt."""
    import torch
    if not 0.0 <= text_weight <= 1.0:
        raise ValueError("text_weight must be between 0 and 1")
    h_text, h_empty = encode(pipe, prompt), encode(pipe, "")
    if text_weight == 1.0:
        h = h_text
    elif text_weight == 0.0:
        h = h_empty
    else:
        h = (h_empty.float() + text_weight * (h_text.float() - h_empty.float())).to(h_text.dtype)
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(pipe.device.type, lambda: None)
    sync()
    start = time.perf_counter()
    with torch.inference_mode():
        out = pipe(prompt_embeds=h, negative_prompt_embeds=h_empty, height=512, width=512,
                   num_inference_steps=int(steps), guidance_scale=float(guidance),
                   generator=torch.Generator("cpu").manual_seed(int(seed)))  # CPU noise, as in notebooks 08 and 11
    sync()
    return Result(out.images[0], time.perf_counter() - start, bool(out.nsfw_content_detected[0]), "live")


def saved(shot: Shot) -> Result:
    from PIL import Image
    import pandas as pd
    row = pd.read_csv(OUT / "samples.csv").set_index("shot_id").loc[shot.shot_id]
    return Result(Image.open(ROOT / row.image_path).convert("RGB"), float(row.seconds), bool(row.safety_flag), "saved")


def run_shots(shot_ids: list[str], pipe=None) -> list[tuple[Shot, Result]]:
    """Generate the shots live if a pipeline is loaded; otherwise show the committed images."""
    results = []
    for shot_id in shot_ids:
        shot = SHOT_BY_ID[shot_id]
        if pipe is None:
            results.append((shot, saved(shot)))
            continue
        result = generate(pipe, shot.prompt, shot.seed, shot.steps, shot.guidance, shot.text_weight)
        LIVE.mkdir(parents=True, exist_ok=True)
        result.image.save(LIVE / f"{shot.shot_id}.png")
        results.append((shot, result))
    return results


def show(items, titles=None, cols: int | None = None, size: float = 3.6):
    """Show images in one row (or a grid) with a title and the time of each image."""
    import matplotlib.pyplot as plt
    items = list(items)
    cols = cols or len(items)
    rows = -(-len(items) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows + 0.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    prompts = {item[0].prompt for item in items if isinstance(item, tuple)}
    for i, (ax, item) in enumerate(zip(axes.flat, items)):
        shot, result = item if isinstance(item, tuple) else (None, item)
        ax.imshow(result.image)
        title = titles[i] if titles else (shot.label if shot else "")
        if shot and len(prompts) > 1:  # different prompts in one figure: name each one
            title = textwrap.fill(f'"{shot.prompt}"', 42) + "\n" + title
        extra = []
        if result.seconds is not None:
            extra.append(f"{result.seconds:.1f} s" + (" (saved run)" if result.source == "saved" else ""))
        if result.safety_flag:
            extra.append("blocked by safety checker")
        ax.set_title(title + ("\n" + ", ".join(extra) if extra else ""), fontsize=10)
    fig.tight_layout()
    plt.show()


def environment(device: str) -> dict:
    import diffusers
    import subprocess
    import torch
    import transformers
    chip = platform.processor()
    if platform.system() == "Darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    elif device == "cuda":
        chip = torch.cuda.get_device_name(0)
    return dict(python=platform.python_version(), platform=platform.platform(), device=device, hardware=chip,
                torch=torch.__version__, diffusers=diffusers.__version__, transformers=transformers.__version__,
                model=MODEL, revision=REVISION, dtype="float16", scheduler="DPMSolverMultistepScheduler",
                scheduler_settings=DPMPP, negative_prompt="", safety_checker=True,
                initial_noise="torch.Generator('cpu').manual_seed(seed)")


def prepare(device: str | None = None):
    """Generate every shot once and commit the images as the offline fallback."""
    import numpy as np
    import pandas as pd
    device = device or pick_device()
    assert device in ("cuda", "mps"), "prepare needs a CUDA GPU or Apple MPS"
    pipe = load_pipeline(device)
    generate(pipe, "warm-up", steps=2)  # the first call compiles kernels; keep it out of the timings
    IMAGES.mkdir(parents=True, exist_ok=True)
    records = []
    for shot in SHOTS:
        result = generate(pipe, shot.prompt, shot.seed, shot.steps, shot.guidance, shot.text_weight)
        path = IMAGES / f"{shot.shot_id}.png"
        result.image.save(path)
        pixels = np.asarray(result.image)
        records.append(dict(**asdict(shot), image_path=path.relative_to(ROOT).as_posix(),
                            image_sha256=sha256_file(path), safety_flag=result.safety_flag,
                            all_black=bool(pixels.max() == 0), seconds=round(result.seconds, 3), device=device))
        print(f"{shot.shot_id:18s} {result.seconds:5.1f} s{'  FLAGGED' if result.safety_flag else ''}", flush=True)
    pd.DataFrame(records).to_csv(OUT / "samples.csv", index=False)
    (OUT / "environment.json").write_text(json.dumps(environment(device), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--device", choices=["cuda", "mps"])
    g = sub.add_parser("generate")
    g.add_argument("prompt")
    g.add_argument("--seed", type=int, default=SEED)
    g.add_argument("--steps", type=int, default=CHOSEN["steps"])
    g.add_argument("--guidance", type=float, default=CHOSEN["guidance"])
    g.add_argument("--weight", type=float, default=CHOSEN["text_weight"])
    g.add_argument("--out", type=Path, default=LIVE / "generated.png")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.device)
    else:
        pipe = load_pipeline()
        result = generate(pipe, args.prompt, args.seed, args.steps, args.guidance, args.weight)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.image.save(args.out)
        print(f"{args.out} ({result.seconds:.1f} s{', blocked by the safety checker' if result.safety_flag else ''})")


if __name__ == "__main__":
    main()
