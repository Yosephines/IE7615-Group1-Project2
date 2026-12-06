"""Features, metrics, tables and figures for the Milestone 3 comparative evaluation.

`extract_all()` reads the saved PNGs and writes Inception and CLIP features (CPU only).
`analyze()` rebuilds every table and figure from those committed features, without the images.
FID, KID and IS follow TorchMetrics exactly (same Inception network, same formulas and seeds);
`tests/test_milestone3.py` checks that this code gives the same FID and IS as notebook 08 for the same images.
"""
from __future__ import annotations

import hashlib
import re
import textwrap

import numpy as np
import pandas as pd
from PIL import Image

import comparative_evaluation as ce

ROOT, OUT, FEATURES, FIG = ce.ROOT, ce.OUT, ce.FEATURES, ce.FIG
DEV_CHUNKS = 8           # the 800 development images give 8 disjoint real sets of 100
BOOTSTRAP = 2000
SPLITS = 5
KID_SUBSETS, KID_SUBSET_SIZE = 100, 50
# Prompts discussed in Aditi's qualitative review (notebook 09); fixed before this analysis.
GRID_PROMPTS = ("e096", "e007", "e044", "e015", "e046", "e056")
GRID_PROMPTS_SHORT = ("e096", "e007", "e044", "e046")  # the shorter version used in the report

COCO_SUPERCATEGORY = {
    "person": ["person"],
    "vehicle": ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"],
    "outdoor": ["traffic light", "fire hydrant", "stop sign", "parking meter", "bench"],
    "animal": ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
    "accessory": ["backpack", "umbrella", "handbag", "tie", "suitcase"],
    "sports": ["frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
               "skateboard", "surfboard", "tennis racket"],
    "kitchen": ["bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl"],
    "food": ["banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"],
    "furniture": ["chair", "couch", "potted plant", "bed", "dining table", "toilet"],
    "electronic": ["tv", "laptop", "mouse", "remote", "keyboard", "cell phone"],
    "appliance": ["microwave", "oven", "toaster", "sink", "refrigerator"],
    "indoor": ["book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"],
}
SUPER_OF = {name: sup for sup, names in COCO_SUPERCATEGORY.items() for name in names}
NUMBER_WORDS = r"\b(?:two|three|four|five|six|seven|eight|nine|ten|dozen|\d+)\b"
SPATIAL_WORDS = (r"\b(?:on top of|next to|in front of|behind|beside|besides|under|underneath|above|below|"
                 r"between|inside|on the side of|across from|near)\b")
TEXT_WORDS = r"\b(?:sign|signs|reads|says|written|writing|letter|letters|words|text)\b"


# ----------------------------------------------------------------------------- feature extraction (CPU)

def generated_sets(include_ours: bool = True) -> dict[str, pd.DataFrame]:
    sets = {}
    samples = pd.read_csv(OUT / "samples.csv") if include_ours else None
    for v in ce.VARIANTS if include_ours else []:
        part = samples.loc[samples.variant_id.eq(v.variant_id)].sort_values("prompt_id")
        assert len(part) == 100, f"{v.variant_id}: {len(part)} images"
        sets[f"gen_{v.variant_id}"] = pd.DataFrame(dict(prompt_id=part.prompt_id, path=part.image_path,
                                                        sha256=part.image_sha256))
    dario = pd.read_csv(ce.QUANT / "samples.csv").sort_values("prompt_id")
    sets["gen_t4_dpmpp_25"] = pd.DataFrame(dict(
        prompt_id=dario.prompt_id,
        path=[(ce.QUANT / p).relative_to(ROOT).as_posix() for p in dario.generated_path],
        sha256=dario.generated_sha256))
    return sets


def all_sets(include_ours: bool = True) -> dict[str, pd.DataFrame]:
    sets = generated_sets(include_ours)
    for name, table in ce.reference_sets().items():
        sets[name] = table[["prompt_id", "path", "sha256"]]
    return sets


def crop_sets() -> dict[str, pd.DataFrame]:
    """Centre-cropped copies of the real photos (local files) for the preprocessing check."""
    sets = {}
    for name, table in ce.reference_sets().items():
        paths = [ce.crop_path(i) for i in table.image_id]
        if not all(p.exists() for p in paths):
            return {}
        sets[f"{name}_crop"] = pd.DataFrame(dict(prompt_id=table.prompt_id.to_numpy(),
                                                 path=[p.relative_to(ROOT).as_posix() for p in paths],
                                                 sha256=[ce.sha256_file(p) for p in paths]))
    return sets


def _load_rgb(path):
    with Image.open(ROOT / path) as image:
        return np.array(image.convert("RGB"))


class Extractor:
    def __init__(self):
        import torch
        from torchmetrics.image.fid import NoTrainInceptionV3
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.inception = NoTrainInceptionV3(name="inception-v3-compat", features_list=["2048", "logits_unbiased"],
                                            antialias=True)
        self.processor = CLIPProcessor.from_pretrained(ce.CLIP_MODEL, revision=ce.CLIP_REVISION, use_fast=False)
        self.clip = CLIPModel.from_pretrained(ce.CLIP_MODEL, revision=ce.CLIP_REVISION).eval()

    def inception_features(self, arrays):
        torch = self.torch
        with torch.inference_mode():
            batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
            pool, logits = self.inception._torch_fidelity_forward(batch)
        return pool.reshape(len(arrays), -1).numpy(), logits.reshape(len(arrays), -1).numpy()

    def clip_images(self, arrays):
        torch = self.torch
        with torch.inference_mode():
            inputs = self.processor(images=[Image.fromarray(a) for a in arrays], return_tensors="pt")
            out = self.clip.get_image_features(pixel_values=inputs.pixel_values)
            out = getattr(out, "pooler_output", out)
            return torch.nn.functional.normalize(out, dim=-1).numpy()

    def clip_texts(self, texts):
        torch = self.torch
        with torch.inference_mode():
            inputs = self.processor(text=list(texts), padding=True, return_tensors="pt")
            out = self.clip.get_text_features(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask)
            out = getattr(out, "pooler_output", out)
            return torch.nn.functional.normalize(out, dim=-1).numpy()


def source_digest(table: pd.DataFrame) -> str:
    return hashlib.sha256("".join(table.sha256).encode()).hexdigest()


def extract_all(batch: int = 10, include_ours: bool = True):
    FEATURES.mkdir(parents=True, exist_ok=True)
    sets = {**all_sets(include_ours), **crop_sets()}
    extractor = None
    prompts = ce.evaluation_prompts()
    text_path = FEATURES / "clip_text_eval.npz"
    if not text_path.exists():
        extractor = extractor or Extractor()
        np.savez_compressed(text_path, prompt_id=prompts.prompt_id.to_numpy().astype(str),
                            clip=extractor.clip_texts(prompts.prompt).astype(np.float32))
    index = []
    for name, table in sets.items():
        path = FEATURES / f"{name}.npz"
        digest = source_digest(table)
        if path.exists() and str(np.load(path)["source_sha256"]) == digest:
            index.append(dict(set=name, images=len(table), source_sha256=digest))
            continue
        extractor = extractor or Extractor()
        pools, logits, clips = [], [], []
        with_clip = not name.startswith("real_") or name in ("real_eval", "real_eval_crop")
        for start in range(0, len(table), batch):
            rows = table.iloc[start:start + batch]
            arrays = []
            for p, h in zip(rows.path, rows.sha256):
                assert ce.sha256_file(ROOT / p) == h, f"image changed: {p}"
                arrays.append(_load_rgb(p))
            pool, logit = extractor.inception_features(arrays)
            pools.append(pool)
            logits.append(logit)
            if with_clip:
                clips.append(extractor.clip_images(arrays))
        payload = dict(prompt_id=table.prompt_id.to_numpy().astype(str), pool=np.concatenate(pools).astype(np.float32),
                       logits=np.concatenate(logits).astype(np.float32), source_sha256=digest)
        if with_clip:
            payload["clip"] = np.concatenate(clips).astype(np.float32)
        np.savez_compressed(path, **payload)
        index.append(dict(set=name, images=len(table), source_sha256=digest))
        print(f"features: {name} ({len(table)} images)", flush=True)
    pd.DataFrame(index).to_csv(FEATURES / "index.csv", index=False)


def load_features(name: str) -> dict:
    with np.load(FEATURES / f"{name}.npz") as data:
        return {k: data[k] for k in data.files}


# ----------------------------------------------------------------------------- metrics (same formulas as TorchMetrics)

def fid(pool_a: np.ndarray, pool_b: np.ndarray) -> float:
    """FID with float64 statistics. tr(sqrt(S_a S_b)) is the nuclear norm of Xa Xb^T / (n - 1)
    for centred feature matrices, which is exact and avoids a 2048 x 2048 eigen-decomposition."""
    a, b = pool_a.astype(np.float64), pool_b.astype(np.float64)
    mu_a, mu_b = a.mean(0), b.mean(0)
    xa, xb = a - mu_a, b - mu_b
    tr_a = (xa ** 2).sum() / (len(a) - 1)
    tr_b = (xb ** 2).sum() / (len(b) - 1)
    cross = np.linalg.svd(xa @ xb.T / np.sqrt((len(a) - 1) * (len(b) - 1)), compute_uv=False).sum()
    return float(((mu_a - mu_b) ** 2).sum() + tr_a + tr_b - 2 * cross)


def fid_torchmetrics(pool_a: np.ndarray, pool_b: np.ndarray) -> float:
    """Reference implementation (TorchMetrics' own function); slow, used by the tests."""
    import torch
    from torchmetrics.image.fid import _compute_fid
    stats = []
    for pool in (pool_a, pool_b):
        x = torch.from_numpy(pool).double()
        n = x.shape[0]
        mu = x.sum(0) / n
        cov = (x.t().mm(x) - n * mu.unsqueeze(1).mm(mu.unsqueeze(0))) / (n - 1)
        stats += [mu, cov]
    return float(_compute_fid(stats[0], stats[1], stats[2], stats[3]))


def inception_score(logits: np.ndarray, seed: int = 42) -> tuple[float, float]:
    import torch
    torch.manual_seed(seed)
    features = torch.from_numpy(logits)
    features = features[torch.randperm(features.shape[0])]
    prob, log_prob = features.softmax(dim=1), features.log_softmax(dim=1)
    scores = []
    for p, lp in zip(prob.chunk(SPLITS, dim=0), log_prob.chunk(SPLITS, dim=0)):
        mean_p = p.mean(dim=0, keepdim=True)
        scores.append((p * (lp - mean_p.log())).sum(dim=1).mean().exp())
    scores = torch.stack(scores)
    return float(scores.mean()), float(scores.std())


def kid(pool_real: np.ndarray, pool_fake: np.ndarray, seed: int = 42) -> tuple[float, float]:
    import torch
    from torchmetrics.image.kid import poly_mmd
    torch.manual_seed(seed)
    real, fake = torch.from_numpy(pool_real), torch.from_numpy(pool_fake)
    values = []
    for _ in range(KID_SUBSETS):
        r = real[torch.randperm(real.shape[0])[:KID_SUBSET_SIZE]]
        f = fake[torch.randperm(fake.shape[0])[:KID_SUBSET_SIZE]]
        values.append(poly_mmd(r, f))
    values = torch.stack(values)
    return float(values.mean()), float(values.std(unbiased=False))


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


# ----------------------------------------------------------------------------- analysis

def prompt_table() -> pd.DataFrame:
    prompts = ce.evaluation_prompts()
    text = load_features("clip_text_eval")
    assert (text["prompt_id"] == prompts.prompt_id.to_numpy()).all()
    real = load_features("real_eval")
    prompts["clip_real"] = (real["clip"] * text["clip"]).sum(1)
    samples = pd.read_csv(OUT / "samples.csv")
    for v in ce.VARIANTS:
        feats = load_features(f"gen_{v.variant_id}")
        assert (feats["prompt_id"] == prompts.prompt_id.to_numpy()).all()
        part = samples.loc[samples.variant_id.eq(v.variant_id)].set_index("prompt_id").loc[prompts.prompt_id]
        prompts[f"clip_{v.variant_id}"] = (feats["clip"] * text["clip"]).sum(1)
        prompts[f"flag_{v.variant_id}"] = (part.safety_flag | part.all_black).to_numpy()
        prompts[f"seconds_{v.variant_id}"] = part.seconds.to_numpy()
    t4 = load_features("gen_t4_dpmpp_25")
    prompts["clip_t4_dpmpp_25"] = (t4["clip"] * text["clip"]).sum(1)
    cats = prompts.categories.str.split(";")
    prompts["n_categories"] = cats.map(len)
    prompts["supercategories"] = cats.map(lambda c: ";".join(sorted({SUPER_OF[x] for x in c if x in SUPER_OF})))
    low = prompts.prompt.str.lower()
    prompts["has_number"] = low.str.contains(NUMBER_WORDS)
    prompts["has_spatial"] = low.str.contains(SPATIAL_WORDS)
    prompts["has_text"] = low.str.contains(TEXT_WORDS)
    return prompts


def metric_table(prompts: pd.DataFrame, rng_seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = load_features("real_eval")
    rng = np.random.default_rng(rng_seed)
    boot_idx = rng.integers(0, 100, size=(BOOTSTRAP, 100))
    gens = {v.variant_id: load_features(f"gen_{v.variant_id}") for v in ce.VARIANTS}
    boot_fid = {k: np.array([fid(g["pool"][i], ref["pool"][i]) for i in boot_idx]) for k, g in gens.items()}
    rows, paired = [], []
    for v in ce.VARIANTS:
        g = gens[v.variant_id]
        clip = prompts[f"clip_{v.variant_id}"].to_numpy()
        valid = ~prompts[f"flag_{v.variant_id}"].to_numpy()
        boot_clip = np.array([clip[i][valid[i]].mean() for i in boot_idx])
        k_mean, k_sd = kid(ref["pool"], g["pool"])
        is_mean, is_sd = inception_score(g["logits"])
        c_lo, c_hi = bootstrap_ci(boot_clip)
        rows.append(dict(variant_id=v.variant_id, role=v.role, label=v.label, sampler=v.sampler, steps=v.steps,
                         guidance=v.guidance, images=100, safety_flags=int((~valid).sum()),
                         fid=fid(g["pool"], ref["pool"]), fid_bootstrap_sd=float(boot_fid[v.variant_id].std()),
                         kid_x1000=1000 * k_mean, kid_sd_x1000=1000 * k_sd, inception_score=is_mean,
                         inception_score_split_sd=is_sd, clip=clip[valid].mean(), clip_ci_low=c_lo,
                         clip_ci_high=c_hi, seconds_per_image=prompts[f"seconds_{v.variant_id}"].mean()))
        if v.variant_id != ce.BASELINE:
            base = prompts[f"clip_{ce.BASELINE}"].to_numpy()
            both = valid & ~prompts[f"flag_{ce.BASELINE}"].to_numpy()
            diff = clip - base
            boot = np.array([diff[i][both[i]].mean() for i in boot_idx])
            fid_diff = boot_fid[v.variant_id] - boot_fid[ce.BASELINE]
            paired.append(dict(variant_id=v.variant_id, compared_with=ce.BASELINE, prompts=int(both.sum()),
                               clip_difference=diff[both].mean(), clip_ci_low=bootstrap_ci(boot)[0],
                               clip_ci_high=bootstrap_ci(boot)[1],
                               clip_better_share=float((diff[both] > 0).mean()),
                               fid_difference=rows[-1]["fid"] - fid(gens[ce.BASELINE]["pool"], ref["pool"]),
                               fid_ci_low=bootstrap_ci(fid_diff)[0], fid_ci_high=bootstrap_ci(fid_diff)[1]))
    real_is, real_is_sd = inception_score(ref["logits"])
    rows.append(dict(variant_id="real_eval", role="Real images", label="COCO evaluation photos (reference)",
                     images=100, safety_flags=0, inception_score=real_is, inception_score_split_sd=real_is_sd,
                     clip=prompts.clip_real.mean(),
                     clip_ci_low=bootstrap_ci(np.array([prompts.clip_real.to_numpy()[i].mean() for i in boot_idx]))[0],
                     clip_ci_high=bootstrap_ci(np.array([prompts.clip_real.to_numpy()[i].mean() for i in boot_idx]))[1]))
    return pd.DataFrame(rows), pd.DataFrame(paired)


def fid_floor() -> pd.DataFrame:
    """Real-vs-real values for sets of 100: what a perfect generator would get at this sample size.
    Each other real set (validation, 8 development chunks) is compared with the evaluation photos
    and, for a like-for-like check, with the generated images of the same evaluation captions."""
    ref = load_features("real_eval")
    val, dev = load_features("real_val"), load_features("real_dev")
    gens = {"chosen": load_features(f"gen_{ce.CHOSEN}"), "baseline": load_features(f"gen_{ce.BASELINE}")}
    sets = [("validation", val["pool"], val["logits"])]
    for k in range(DEV_CHUNKS):
        sl = slice(100 * k, 100 * (k + 1))
        sets.append((f"development {k + 1}", dev["pool"][sl], dev["logits"][sl]))
    rows = []
    for name, pool, logits in sets:
        rows.append(dict(real_set=name, images=len(pool), fid_eval_photos_vs_set=fid(ref["pool"], pool),
                         fid_chosen_generated_vs_set=fid(gens["chosen"]["pool"], pool),
                         fid_baseline_generated_vs_set=fid(gens["baseline"]["pool"], pool),
                         kid_x1000_eval_photos_vs_set=1000 * kid(pool, ref["pool"])[0],
                         kid_x1000_chosen_generated_vs_set=1000 * kid(pool, gens["chosen"]["pool"])[0],
                         inception_score=inception_score(logits)[0]))
    return pd.DataFrame(rows)


def preprocessing_check() -> pd.DataFrame:
    """The dataset preprocessing pads the real photos to a square with gray bars; generated images have no bars.
    The same metrics with centre-cropped photos show how much of the gap the bars cause."""
    rows = []
    for label, suffix in (("gray padding (dataset preprocessing)", ""), ("centre crop", "_crop")):
        ref = load_features(f"real_eval{suffix}")
        val, dev = load_features(f"real_val{suffix}"), load_features(f"real_dev{suffix}")
        others = [val["pool"]] + [dev["pool"][100 * k:100 * (k + 1)] for k in range(DEV_CHUNKS)]
        row = dict(real_photos=label,
                   fid_real_vs_real_mean=np.mean([fid(ref["pool"], o) for o in others]),
                   kid_x1000_real_vs_real_mean=1000 * np.mean([kid(o, ref["pool"])[0] for o in others]),
                   inception_score_real=inception_score(ref["logits"])[0])
        for v in ce.VARIANTS:
            g = load_features(f"gen_{v.variant_id}")
            row[f"fid_{v.variant_id}"] = fid(g["pool"], ref["pool"])
            row[f"kid_x1000_{v.variant_id}"] = 1000 * kid(ref["pool"], g["pool"])[0]
        rows.append(row)
    return pd.DataFrame(rows)


def device_check(prompts: pd.DataFrame) -> pd.DataFrame:
    """Same setting (DPM-Solver++ 25, guidance 7.5) generated on Dario's Tesla T4 and on our M1 Max."""
    ref = load_features("real_eval")
    mac, t4 = load_features(f"gen_{ce.CHOSEN}"), load_features("gen_t4_dpmpp_25")
    sets = generated_sets()
    diffs, identical = [], 0
    for a, b in zip(sets[f"gen_{ce.CHOSEN}"].path, sets["gen_t4_dpmpp_25"].path):
        x, y = _load_rgb(a).astype(np.int16), _load_rgb(b).astype(np.int16)
        diffs.append(np.abs(x - y).mean())
        identical += int(np.array_equal(x, y))
    clip_gap = (prompts[f"clip_{ce.CHOSEN}"] - prompts.clip_t4_dpmpp_25).abs()
    return pd.DataFrame([dict(
        setting="DPM-Solver++ 2M, 25 steps, guidance 7.5", fid_mac=fid(mac["pool"], ref["pool"]),
        fid_t4=fid(t4["pool"], ref["pool"]), fid_mac_vs_t4=fid(mac["pool"], t4["pool"]),
        clip_mac=prompts[f"clip_{ce.CHOSEN}"].mean(), clip_t4=prompts.clip_t4_dpmpp_25.mean(),
        mean_abs_clip_gap=clip_gap.mean(), mean_abs_pixel_difference=float(np.mean(diffs)),
        identical_images=identical, images=len(diffs))])


def category_table(prompts: pd.DataFrame, rng_seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(rng_seed)
    groups = {"All prompts": np.ones(len(prompts), bool)}
    for sup in COCO_SUPERCATEGORY:
        groups[f"Shows: {sup}"] = prompts.supercategories.str.split(";").map(lambda s, sup=sup: sup in s).to_numpy()
    groups["Caption has a number"] = prompts.has_number.to_numpy()
    groups["Caption has a spatial relation"] = prompts.has_spatial.to_numpy()
    groups["Caption mentions text or a sign"] = prompts.has_text.to_numpy()
    groups["Busy scene (5+ object types)"] = (prompts.n_categories >= 5).to_numpy()
    groups["Simple scene (1-2 object types)"] = (prompts.n_categories <= 2).to_numpy()
    gen = prompts[f"clip_{ce.CHOSEN}"].to_numpy()
    real = prompts.clip_real.to_numpy()
    gain = gen - prompts["clip_dpmpp_25_g1"].to_numpy()
    valid = ~prompts[f"flag_{ce.CHOSEN}"].to_numpy() & ~prompts["flag_dpmpp_25_g1"].to_numpy()
    rows = []
    for name, mask in groups.items():
        m = mask & valid
        if m.sum() < 5:
            continue
        idx = np.flatnonzero(m)
        boot = np.array([gen[rng.choice(idx, len(idx))].mean() for _ in range(BOOTSTRAP)])
        rows.append(dict(group=name, prompts=int(m.sum()), clip_generated=gen[m].mean(),
                         clip_ci_low=bootstrap_ci(boot)[0], clip_ci_high=bootstrap_ci(boot)[1],
                         clip_real_photo=real[m].mean(), generated_minus_real=(gen - real)[m].mean(),
                         guidance_gain_vs_g1=gain[m].mean()))
    return pd.DataFrame(rows)


def spearman(a, b) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def analyze():
    prompts = prompt_table()
    metrics, paired = metric_table(prompts)
    floor = fid_floor()
    device = device_check(prompts)
    preprocessing = preprocessing_check()
    categories = category_table(prompts)
    keep = ["prompt_id", "pair_id", "prompt", "seed", "categories", "supercategories", "n_categories",
            "has_number", "has_spatial", "has_text", "clip_real"] + \
           [c for c in prompts.columns if c.startswith(("clip_", "flag_", "seconds_")) and c != "clip_real"]
    prompts[keep].to_csv(OUT / "prompt_scores.csv", index=False)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    paired.to_csv(OUT / "paired_vs_baseline.csv", index=False)
    floor.to_csv(OUT / "fid_floor_real_vs_real.csv", index=False)
    device.to_csv(OUT / "device_check.csv", index=False)
    preprocessing.to_csv(OUT / "preprocessing_check.csv", index=False)
    categories.to_csv(OUT / "category_alignment.csv", index=False)
    notes = dict(spearman_clip_generated_vs_real_photo=spearman(prompts[f"clip_{ce.CHOSEN}"], prompts.clip_real))
    pd.Series(notes).to_csv(OUT / "notes.csv", header=["value"])
    import comparison_figures
    comparison_figures.make_all(prompts, metrics, paired, floor, categories)
    show = metrics[["variant_id", "fid", "kid_x1000", "inception_score", "clip", "seconds_per_image",
                    "safety_flags"]].round(3)
    print(show.to_string(index=False))
    print(paired.round(4).to_string(index=False))
    print(floor.round(2).to_string(index=False))
    print(device.round(4).T.to_string())
    print(preprocessing.round(2).T.to_string())
    print(notes)
