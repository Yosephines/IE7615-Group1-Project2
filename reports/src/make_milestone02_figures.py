"""Collect the Milestone 2 figures used by the report PDFs into reports/src/figures/m2/.

Only committed files are read, so this runs on a CPU without model weights:
    python reports/src/make_milestone02_figures.py
"""
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/src/figures/m2"
NOISE = ROOT / "results/noise_schedule/figures"


def font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def to_jpg(src, name, max_side=1800):
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        im.save(OUT / name, quality=88)


def conditioning_grid():
    """Text-weight (alpha) comparison from the integration run: four validation prompts x alpha 0, 0.5, 1."""
    import csv
    rows = [r for r in csv.DictReader((ROOT / "results/test_prompts.csv").open(encoding="utf-8"))
            if r["split"] == "validation"]
    tile, pad, label_h, head = 300, 8, 26, 30
    canvas = Image.new("RGB", (pad + 3 * (tile + pad), len(rows) * (head + label_h + tile + pad)), "white")
    draw, f, fb = ImageDraw.Draw(canvas), font(17), font(18)
    y = 0
    for r in rows:
        draw.text((pad, y + 6), f'{r["prompt_id"]} | seed {r["seed"]} | "{r["prompt"]}"', font=fb, fill="#0b0b0b")
        for j, w in enumerate(("0.0", "0.5", "1.0")):
            x = pad + j * (tile + pad)
            draw.text((x, y + head + 2), f"alpha = {w}", font=f, fill="#52514e")
            with Image.open(ROOT / f"results/images/{r['prompt_id']}_weight_{w}.png") as im:
                canvas.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (x, y + head + label_h))
        y += head + label_h + tile + pad
    canvas.save(OUT / "conditioning_alpha.jpg", quality=88)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    to_jpg(ROOT / "reports/milestone2_baseline_gallery.png", "baseline_gallery.jpg")
    conditioning_grid()
    to_jpg(ROOT / "results/guidance_scale/guidance_examples.png", "guidance_examples.jpg")
    shutil.copy(ROOT / "results/guidance_scale/guidance_summary.png", OUT / "guidance_summary.png")
    for name in ("schedule_curves.png", "quality_vs_compute.png", "convergence.png", "paired_vs_pndm25.png"):
        shutil.copy(NOISE / name, OUT / name)
    for path in NOISE.glob("*.jpg"):
        to_jpg(path, path.name)
    print(f"Wrote {len(list(OUT.iterdir()))} files to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
