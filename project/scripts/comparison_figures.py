"""Figures for the Milestone 3 comparative evaluation (rebuilt by `comparative_evaluation.py analyze`)."""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import comparative_evaluation as ce

FIG = ce.FIG
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
SHORT = {"pndm_25": "PNDM 25\n(M1 baseline)", "dpmpp_25": "DPM++ 25\n(chosen)", "dpmpp_10": "DPM++ 10\n(fast)",
         "dpmpp_25_g3": "DPM++ 25,\nguidance 3", "dpmpp_25_g1": "DPM++ 25,\nguidance 1"}
ONE_LINE = {k: v.replace("\n", " ") for k, v in SHORT.items()}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False, "figure.dpi": 100,
})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def metrics_figure(metrics: pd.DataFrame, floor: pd.DataFrame):
    gen = metrics.loc[metrics.variant_id.isin(SHORT)].reset_index(drop=True)
    real = metrics.loc[metrics.variant_id.eq("real_eval")].iloc[0]
    y = np.arange(len(gen))[::-1]
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.3), sharey=True)
    panels = [
        ("fid", "fid_bootstrap_sd", None, "FID to the 100 evaluation photos", "lower = closer"),
        ("kid_x1000", "kid_sd_x1000", None, "KID x 1000", "lower = closer"),
        ("inception_score", "inception_score_split_sd", None, "Inception Score", "higher = more confident"),
        ("clip", None, ("clip_ci_low", "clip_ci_high"), "CLIP image-text cosine", "higher = closer to caption"),
    ]
    for ax, (col, sd, ci, title, hint) in zip(axes, panels):
        if col == "fid":
            lo, hi = floor.fid_eval_photos_vs_set.min(), floor.fid_eval_photos_vs_set.max()
            ax.axvspan(lo, hi, color=GRID, alpha=0.8, lw=0)
            ax.text((lo + hi) / 2, y.max() + 0.62, "other real\nphotos", ha="center", va="bottom", fontsize=7, color=INK2)
        elif col == "kid_x1000":
            lo, hi = floor.kid_x1000_eval_photos_vs_set.min(), floor.kid_x1000_eval_photos_vs_set.max()
            ax.axvspan(lo, hi, color=GRID, alpha=0.8, lw=0)
            ax.text((lo + hi) / 2, y.max() + 0.62, "other real\nphotos", ha="center", va="bottom", fontsize=7, color=INK2)
        else:
            ax.axvline(real[col], color=MUTED, lw=1, ls="--")
            ax.text(real[col], y.max() + 0.62, "real\nphotos", ha="center", va="bottom", fontsize=7, color=INK2)
        if sd:
            ax.hlines(y, gen[col] - gen[sd], gen[col] + gen[sd], color=BLUE, lw=2)
        if ci:
            ax.hlines(y, gen[ci[0]], gen[ci[1]], color=BLUE, lw=2)
        ax.plot(gen[col], y, "o", color=BLUE, ms=6, mec="white", mew=1.2)
        ax.set_title(title)
        ax.set_xlabel(hint)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, y.max() + 1.5)
    axes[0].set_yticks(y, [ONE_LINE[v] for v in gen.variant_id])
    fig.text(0.5, -0.06, "100 held-out captions, one image each (same seeds for every variant). Whiskers: FID bootstrap SD, KID and IS "
             "spread over subsets/splits, CLIP 95% bootstrap interval over prompts. Grey band: another 100 real COCO "
             "photos compared with the same evaluation photos.", ha="center", fontsize=7.5, color=INK2, wrap=True)
    fig.tight_layout()
    _save(fig, "comparison_metrics.png")


def tradeoff_figure(metrics: pd.DataFrame):
    gen = metrics.loc[metrics.variant_id.isin(SHORT)].set_index("variant_id")
    real = metrics.loc[metrics.variant_id.eq("real_eval")].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    ax = axes[0]
    path = ["dpmpp_25_g1", "dpmpp_25_g3", "dpmpp_25"]
    ax.plot(gen.loc[path, "kid_x1000"], gen.loc[path, "clip"], color=BLUE, lw=1.5, zorder=1)
    offsets = {"dpmpp_25": ((-4, 7), "right"), "pndm_25": ((7, 1), "left"), "dpmpp_10": ((7, -10), "left"),
               "dpmpp_25_g3": ((-7, -4), "right"), "dpmpp_25_g1": ((-7, 4), "right")}
    for vid, row in gen.iterrows():
        color = BLUE if vid in path else ORANGE
        ax.plot(row.kid_x1000, row["clip"], "o", color=color, ms=7, mec="white", mew=1.2, zorder=2)
        (dx, dy), ha = offsets[vid]
        ax.annotate(ONE_LINE[vid], (row.kid_x1000, row["clip"]), textcoords="offset points", xytext=(dx, dy),
                    ha=ha, fontsize=7.5, color=INK2)
    ax.set_xlim(0, gen.kid_x1000.max() * 1.1)
    ax.axhline(real["clip"], color=MUTED, lw=1, ls="--")
    ax.annotate("real photos (CLIP)", (ax.get_xlim()[0], real["clip"]), textcoords="offset points", xytext=(2, 3),
                fontsize=7, color=INK2)
    ax.set(title="Alignment vs fidelity", xlabel="KID x 1000 (lower = closer to real photos)",
           ylabel="CLIP image-text cosine")
    ax = axes[1]
    for vid, row in gen.iterrows():
        color = BLUE if vid in path else ORANGE
        ax.plot(row.seconds_per_image, row.kid_x1000, "o", color=color, ms=7, mec="white", mew=1.2)
        ax.annotate(ONE_LINE[vid], (row.seconds_per_image, row.kid_x1000), textcoords="offset points",
                    xytext=(6, -3), fontsize=7.5, color=INK2)
    ax.set(title="Fidelity vs compute", xlabel="Seconds per image (Apple M1 Max)", ylabel="KID x 1000")
    ax.set_xlim(0, gen.seconds_per_image.max() * 1.45)
    fig.text(0.5, -0.04, "Blue: guidance 1 -> 3 -> 7.5 with DPM-Solver++ 25 steps. Orange: the sampler and step "
             "variants at guidance 7.5.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    _save(fig, "tradeoffs.png")


def category_figure(prompts: pd.DataFrame, categories: pd.DataFrame):
    cats = categories.loc[categories.group.ne("All prompts")].sort_values("clip_generated")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    y = np.arange(len(cats))
    ax.hlines(y, cats.clip_ci_low, cats.clip_ci_high, color=BLUE, lw=2)
    ax.plot(cats.clip_generated, y, "o", color=BLUE, ms=6, mec="white", mew=1.2, label="generated (chosen setting)")
    ax.plot(cats.clip_real_photo, y, "D", color=MUTED, ms=5, mec="white", mew=1, label="real COCO photo")
    ax.set_yticks(y, [f"{g} (n={n})" for g, n in zip(cats.group, cats.prompts)])
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Mean CLIP image-text cosine")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=2, fontsize=7.5, borderaxespad=0)
    ax.set_title("Alignment by prompt group", pad=22)
    ax = axes[1]
    gen, real = prompts[f"clip_{ce.CHOSEN}"], prompts.clip_real
    lo, hi = min(gen.min(), real.min()) - 0.01, max(gen.max(), real.max()) + 0.01
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
    ax.plot(real, gen, "o", color=BLUE, ms=4.5, alpha=0.8, mec="white", mew=0.6)
    gap = (gen - real)
    marked = set(gap.nsmallest(3).index) | set(gap.nlargest(2).index) | set(
        prompts.index[prompts.prompt_id.isin(["e056", "e046"])])
    for i in marked:
        ax.annotate(prompts.prompt_id[i], (real[i], gen[i]), textcoords="offset points", xytext=(4, 3),
                    fontsize=7, color=INK2)
    ax.set(title="Per prompt: generated vs real photo", xlabel="CLIP of the real COCO photo",
           ylabel="CLIP of the generated image", xlim=(lo, hi), ylim=(lo, hi))
    ax.text(hi - 0.003, lo + 0.004, "below the line: the photo\nmatches its caption better", ha="right",
            va="bottom", fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, "category_alignment.png")


def _font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
                 "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def comparison_grid(prompts: pd.DataFrame, grid_prompts, tile=190, name="comparison_grid.jpg"):
    """Rows: prompts. Columns: the real photo and the five variants (same seed)."""
    import comparison_metrics as cm
    sets = cm.generated_sets()
    refs = ce.reference_sets()["real_eval"].set_index("prompt_id")
    table = prompts.set_index("prompt_id")
    columns = [("real", "Real COCO photo")] + [(v.variant_id, ONE_LINE[v.variant_id]) for v in ce.VARIANTS]
    font, small, bold = _font(13), _font(12), _font(14)
    pad, head, text_w = 6, 34, 210
    row_h = tile + 30 + pad
    width = text_w + len(columns) * (tile + pad) + pad
    canvas = Image.new("RGB", (width, head + len(grid_prompts) * row_h), "white")
    draw = ImageDraw.Draw(canvas)
    for c, (_, label) in enumerate(columns):
        draw.text((text_w + pad + c * (tile + pad), 10), label, font=bold, fill=INK)
    for r, pid in enumerate(grid_prompts):
        y = head + r * row_h
        caption = "\n".join(textwrap.wrap(f'{pid}: "{table.loc[pid, "prompt"]}"', 26))
        draw.multiline_text((pad, y + 4), caption, font=small, fill=INK, spacing=3)
        for c, (vid, _) in enumerate(columns):
            x = text_w + pad + c * (tile + pad)
            if vid == "real":
                path, score, flagged = refs.loc[pid, "path"], table.loc[pid, "clip_real"], False
            else:
                part = sets[f"gen_{vid}"].set_index("prompt_id")
                path, score = part.loc[pid, "path"], table.loc[pid, f"clip_{vid}"]
                flagged = bool(table.loc[pid, f"flag_{vid}"])
            with Image.open(ce.ROOT / path) as im:
                canvas.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
            draw.text((x, y + tile + 4), "safety block" if flagged else f"CLIP {score:.3f}", font=font, fill=INK2)
    canvas.save(FIG / name, quality=90)


def make_all(prompts, metrics, paired, floor, categories):
    metrics_figure(metrics, floor)
    tradeoff_figure(metrics)
    category_figure(prompts, categories)
    if all((ce.ROOT / p).exists() for p in pd.read_csv(ce.OUT / "samples.csv").image_path):
        import comparison_metrics as cm
        comparison_grid(prompts, cm.GRID_PROMPTS)
        comparison_grid(prompts, cm.GRID_PROMPTS_SHORT, name="comparison_grid_short.jpg")
    print(f"Figures written to {FIG.relative_to(ce.ROOT)}")
