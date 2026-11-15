"""Figures for the Milestone 2 noise-schedule and sampler experiment.

Charts are rebuilt from the committed CSV files. Image grids need the local image
cache written by `noise_schedule_experiment.py run`; without it they are skipped
and the committed JPG files stay as they are.
"""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import noise_schedule_experiment as exp

FIG = exp.OUT / "figures"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
# Categorical slots in fixed order (validated reference palette, light mode).
SAMPLER_COLORS = {"ddpm": "#2a78d6", "ddim": "#eb6834", "pndm": "#1baf7a", "dpmpp_2m": "#eda100"}
SCHEDULE_COLORS = {"scaled_linear (trained)": "#2a78d6", "linear": "#eb6834", "cosine": "#1baf7a"}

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


def schedule_figure():
    curves = exp.schedule_curves()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9))
    for name, g in curves.groupby("schedule", sort=False):
        for ax, col in zip(axes, ["alpha_bar", "log_snr"]):
            ax.plot(g.timestep, g[col], color=SCHEDULE_COLORS[name], lw=2, label=name)
    axes[0].set(title="Signal kept at each timestep", xlabel="Training timestep t", ylabel="alpha_bar(t)")
    axes[1].set(title="Signal-to-noise ratio", xlabel="Training timestep t", ylabel="log SNR")
    axes[1].set_ylim(-12, 10)
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "schedule_curves.png")


def quality_compute_figure(summary: pd.DataFrame):
    s = summary.loc[summary.experiment.eq("sampler_steps")]
    ref = summary.loc[summary.config_id.eq(exp.REFERENCE)].iloc[0]
    panels = [("mean_clip", "Image-text alignment", "Mean CLIP cosine (higher = closer)"),
              ("ref_latent_rmse", "Distance to the DDIM-100 result", "Latent RMSE (lower = closer)"),
              ("diversity", "Variation across seeds", "Mean 1 - cosine between seeds")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
    for ax, (col, title, ylabel) in zip(axes, panels):
        if col != "ref_latent_rmse":
            ax.axhline(ref[col], color=MUTED, lw=1, ls="--")
            ax.annotate("DDIM, 100 steps", (10, ref[col]), textcoords="offset points", xytext=(0, 4),
                        fontsize=7, color=INK2)
        for sampler, g in s.groupby("sampler", sort=False):
            g = g.sort_values("steps")
            ax.plot(g.steps, g[col], color=SAMPLER_COLORS[sampler], lw=2, marker="o", ms=5,
                    mec="white", mew=1, label=exp.SAMPLER_NAMES[sampler])
        ax.set_xticks([10, 25, 50])
        ax.set(title=title, xlabel="Sampling steps", ylabel=ylabel)
    axes[0].legend(loc="lower right", fontsize=8)
    sec = s.groupby("steps").seconds_per_image.mean()
    fig.text(0.5, -0.04, "Time per image grows with the number of steps and is almost the same for every sampler: "
             + ", ".join(f"{n} steps = {v:.1f} s" for n, v in sec.items()) + " (Apple M1 Max).",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    _save(fig, "quality_vs_compute.png")


def convergence_figure(diags: pd.DataFrame):
    curves = exp.convergence_curves(diags)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0))
    for sampler in exp.SAMPLER_NAMES:
        g = curves.loc[curves.config_id.eq(f"{sampler}_25")]
        for ax, col in zip(axes, ["rel_distance_to_final", "latent_std"]):
            ax.plot(g.progress, g[col], color=SAMPLER_COLORS[sampler], lw=2, label=exp.SAMPLER_NAMES[sampler])
    axes[0].set(title="Distance to the final latent", xlabel="Fraction of sampling steps completed",
                ylabel="Relative L2 distance")
    axes[1].set(title="Spread of the latent values", xlabel="Fraction of sampling steps completed",
                ylabel="Latent standard deviation")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Sampler diagnostics, 25 steps (mean over all prompts and seeds)", fontsize=10,
                 fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    _save(fig, "convergence.png")


def paired_figure(paired: pd.DataFrame, summary: pd.DataFrame):
    p = paired.merge(summary[["config_id", "label"]], on="config_id")
    p = p.loc[p.config_id.ne(exp.BASELINE)].iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    y = np.arange(len(p))
    ax.axvline(0, color=MUTED, lw=1)
    ax.hlines(y, p.ci_low, p.ci_high, color="#2a78d6", lw=2)
    ax.plot(p.mean_clip_difference, y, "o", color="#2a78d6", ms=6, mec="white", mew=1.5)
    ax.set_yticks(y, p.label)
    ax.grid(axis="y", visible=False)
    ax.set(title="CLIP alignment change compared with PNDM, 25 steps",
           xlabel=f"Mean CLIP cosine difference (95% bootstrap interval over {int(p.prompts.max())} prompts)")
    fig.tight_layout()
    _save(fig, "paired_vs_pndm25.png")


# ----------------------------------------------------------------------------- image grids

def _font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
                 "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _grid(cells, columns, title, path, tile=200, header=None):
    """cells: list of (image_path, caption lines)."""
    font, title_font = _font(13), _font(15)
    caption_h, pad = 34, 6
    rows = int(np.ceil(len(cells) / columns))
    wrapped = textwrap.fill(title, width=int(columns * tile / 8.5))
    header = header or (18 * (wrapped.count("\n") + 1) + 12)
    canvas = Image.new("RGB", (columns * (tile + pad) + pad, header + rows * (tile + caption_h + pad)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.multiline_text((pad, 6), wrapped, font=title_font, fill=INK)
    for k, (img_path, caption) in enumerate(cells):
        r, c = divmod(k, columns)
        x, y = pad + c * (tile + pad), header + r * (tile + caption_h + pad)
        draw.multiline_text((x, y), caption, font=font, fill=INK, spacing=2)
        with Image.open(img_path) as im:
            canvas.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (x, y + caption_h))
    canvas.save(path, quality=90)


def image_grids(logs: pd.DataFrame):
    images = exp.CACHE / "images"
    if not images.exists():
        print("Local image cache not found; image grids were not rebuilt.")
        return
    FIG.mkdir(parents=True, exist_ok=True)
    (exp.OUT / "galleries").mkdir(exist_ok=True)
    prompts = exp.load_prompts().set_index("prompt_id")
    indexed = logs.set_index(["prompt_id", "seed", "config_id"])
    score, flagged = indexed.clip_cosine, indexed.safety_flag.astype(bool) | indexed.blank.astype(bool)
    seed = exp.SEEDS[0]

    def cell(pid, cid, s=seed, short=None):
        label = short or exp.CONFIG_BY_ID[cid].label
        detail = "safety block" if flagged[(pid, s, cid)] else f"CLIP {score[(pid, s, cid)]:.3f}"
        return (images / f"{exp.image_key(pid, s, cid)}.png", f"{label}\nseed {s} | {detail}")

    for pid in exp.DISPLAY_PROMPTS:
        prompt = prompts.loc[pid, "prompt"]
        cells = [cell(pid, f"{sampler}_{steps}", short=f"{exp.SAMPLER_NAMES[sampler]}, {steps} steps")
                 for sampler in exp.SAMPLER_NAMES for steps in (10, 25, 50)]
        _grid(cells, 3, f"{pid}: \"{prompt}\"  (guidance 7.5, seed {seed}; rows = sampler, columns = steps)",
              FIG / f"sampler_steps_{pid}.jpg")
        schedule_ids = [("pndm_25", "PNDM 25 (pipeline default)"), ("ddim_25", "DDIM 25, leading"),
                        ("ddim_25_trailing", "DDIM 25, trailing"), ("dpmpp_2m_25", "DPM++ 2M 25, default"),
                        ("dpmpp_2m_25_karras", "DPM++ 2M 25, Karras"), ("ddim_100", "DDIM 100 (reference)"),
                        ("ddim_25_linear", "DDIM 25, linear betas"), ("ddim_25_cosine", "DDIM 25, cosine betas")]
        _grid([cell(pid, cid, short=short) for cid, short in schedule_ids], 4,
              f"{pid}: \"{prompt}\"  (guidance 7.5, seed {seed}; noise-schedule variants)",
              FIG / f"schedule_{pid}.jpg")

    for pid, row in prompts.iterrows():
        cells = [cell(pid, c.config_id, s, short=c.config_id) for s in exp.SEEDS for c in exp.CONFIGS]
        _grid(cells, len(exp.CONFIGS), f"{pid}: \"{row.prompt}\"  (guidance 7.5; rows = seeds 1001, 2001, 3001)",
              exp.OUT / "galleries" / f"{pid}.jpg", tile=150)


def make_all(logs, summary, paired, diags):
    schedule_figure()
    quality_compute_figure(summary)
    convergence_figure(diags)
    paired_figure(paired, summary)
    image_grids(logs)
    try:
        shown = FIG.relative_to(exp.ROOT)
    except ValueError:
        shown = FIG
    print(f"Figures written to {shown}")
