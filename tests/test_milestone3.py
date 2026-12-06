"""Milestone 3 regression checks (CPU only, no diffusion weights needed).

Run from the repository root:  python -m pytest tests
They check that the comparative evaluation uses the same prompts, seeds and metric code as
the quantitative evaluation (notebook 08), that the committed images and features belong
together, and that every number in the Milestone 3 documents follows from the committed files.
The Inception network weights (about 100 MB) are not needed: metrics are recomputed from
the committed features.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project" / "scripts"))
import comparative_evaluation as ce  # noqa: E402

RESULTS = ROOT / "results"
QUANT = RESULTS / "milestone03_quantitative_results"
QUAL = RESULTS / "milestone03_qualitative"
SENS = RESULTS / "milestone03_sensitivity"
COMP = RESULTS / "milestone03_comparison"
have_comparison = pytest.mark.skipif(not (COMP / "metrics.csv").exists(), reason="comparison not analysed yet")


# ----------------------------------------------------------------------------- shared evaluation set

def test_evaluation_prompts_match_notebook_08():
    prompts = ce.evaluation_prompts()
    dario = pd.read_csv(QUANT / "samples.csv")
    assert prompts.prompt_id.tolist() == dario.prompt_id.tolist()
    assert prompts.seed.tolist() == list(range(10001, 10101))
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    assert set(prompts.pair_id) == set(manifest.loc[manifest.split.eq("evaluation"), "pair_id"])


def test_variants_cover_the_plan():
    ids = [v.variant_id for v in ce.VARIANTS]
    assert len(set(ids)) == 5 and ce.BASELINE in ids and ce.CHOSEN in ids
    chosen = ce.VARIANT_BY_ID[ce.CHOSEN]
    proto = json.loads((QUANT / "protocol.json").read_text())
    assert (chosen.steps, chosen.guidance) == (proto["steps"], proto["guidance_scale"])
    assert {v.guidance for v in ce.VARIANTS if v.sampler == "dpmpp_2m" and v.steps == 25} == {1.0, 3.0, 7.5}


@pytest.mark.skipif(not (COMP / "environment.json").exists(), reason="comparison not run yet")
def test_dpmpp_scheduler_matches_notebook_08():
    pytest.importorskip("diffusers")
    base = json.loads((COMP / "environment.json").read_text())["base_scheduler_config"]
    ce.check_dpmpp_matches_notebook_08(dict(ce.make_scheduler(base, "dpmpp_2m").config))


# ----------------------------------------------------------------------------- teammates' deliverables

def test_quantitative_run_files_are_complete():
    samples = pd.read_csv(QUANT / "samples.csv")
    refs = pd.read_csv(QUANT / "reference_files.csv")
    for path, digest in zip(samples.generated_path, samples.generated_sha256):
        assert ce.sha256_file(QUANT / path) == digest
    for path, digest in zip(refs.reference_path, refs.reference_sha256):
        assert ce.sha256_file(QUANT / path) == digest


def test_sensitivity_galleries_cover_every_prompt_and_seed():
    runs = pd.read_csv(SENS / "run_metrics.csv")
    expected = {f"{p}_seed{s}.jpg" for p, s in runs[["prompt_id", "seed"]].drop_duplicates().itertuples(index=False)}
    assert {p.name for p in (SENS / "galleries").glob("*.jpg")} == expected
    assert len(runs) == 1600 and runs.config_id.nunique() == 10


# ----------------------------------------------------------------------------- comparison run

@have_comparison
def test_generated_images_match_the_log():
    samples = pd.read_csv(COMP / "samples.csv")
    assert len(samples) == 500
    for v in ce.VARIANTS:
        part = samples.loc[samples.variant_id.eq(v.variant_id)]
        assert len(part) == 100 and part.prompt_id.is_unique
        assert (part.steps == v.steps).all() and (part.guidance == v.guidance).all() and (part.sampler == v.sampler).all()
        assert (part.seed.to_numpy() == part.prompt_id.str[1:].astype(int).to_numpy() + 10000).all()
    for path, digest in zip(samples.image_path, samples.image_sha256):
        assert ce.sha256_file(ROOT / path) == digest
    assert json.loads((COMP / "protocol.json").read_text())["protocol_sha256"] == ce.protocol()["protocol_sha256"]


@have_comparison
def test_features_belong_to_the_images():
    import comparison_metrics as cm
    index = pd.read_csv(COMP / "features" / "index.csv").set_index("set")
    for name, table in cm.all_sets().items():
        feats = cm.load_features(name)
        assert str(feats["source_sha256"]) == index.loc[name, "source_sha256"] == cm.source_digest(table)
        assert feats["pool"].shape == (len(table), 2048) and feats["logits"].shape == (len(table), 1008)
        assert list(feats["prompt_id"]) == list(table.prompt_id)


@have_comparison
def test_notebook_08_metrics_are_reproduced():
    pytest.importorskip("torchmetrics")
    import comparison_metrics as cm
    dario = pd.read_csv(QUANT / "metrics.csv").set_index(["metric", "distribution"])
    gen, ref = cm.load_features("gen_t4_dpmpp_25"), cm.load_features("real_eval")
    assert cm.fid(gen["pool"], ref["pool"]) == pytest.approx(dario.loc[("FID", "Generated vs. reference"), "value"], abs=1e-3)
    assert cm.fid_torchmetrics(gen["pool"], ref["pool"]) == pytest.approx(
        dario.loc[("FID", "Generated vs. reference"), "value"], abs=1e-4)
    assert cm.inception_score(gen["logits"])[0] == pytest.approx(dario.loc[("IS", "Generated"), "value"], abs=1e-4)
    assert cm.inception_score(ref["logits"])[0] == pytest.approx(dario.loc[("IS", "Reference (context)"), "value"], abs=1e-4)


@have_comparison
def test_clip_scores_match_the_qualitative_notebook():
    import comparison_metrics as cm
    text, gen = cm.load_features("clip_text_eval"), cm.load_features("gen_t4_dpmpp_25")
    ours = (gen["clip"] * text["clip"]).sum(1)
    aditi = pd.read_csv(QUAL / "clip_alignment_scores.csv").sort_values("prompt_id")
    assert list(aditi.prompt_id) == list(gen["prompt_id"])
    assert np.abs(ours - aditi.clip_similarity.to_numpy()).max() < 2e-3


@have_comparison
def test_committed_tables_follow_from_the_features():
    pytest.importorskip("torchmetrics")
    import comparison_metrics as cm
    prompts = cm.prompt_table()
    metrics, paired = cm.metric_table(prompts)
    saved = pd.read_csv(COMP / "metrics.csv")
    for col in ("fid", "kid_x1000", "inception_score", "clip", "fid_bootstrap_sd"):
        assert np.allclose(metrics[col].astype(float), saved[col].astype(float), equal_nan=True, atol=1e-6), col
    saved_paired = pd.read_csv(COMP / "paired_vs_baseline.csv")
    assert np.allclose(paired[["clip_difference", "clip_ci_low", "fid_difference", "fid_ci_low"]],
                       saved_paired[["clip_difference", "clip_ci_low", "fid_difference", "fid_ci_low"]], atol=1e-6)
    floor = cm.fid_floor()
    assert np.allclose(floor.fid_eval_photos_vs_set, pd.read_csv(COMP / "fid_floor_real_vs_real.csv").fid_eval_photos_vs_set)
    assert np.allclose(cm.category_table(prompts).clip_generated, pd.read_csv(COMP / "category_alignment.csv").clip_generated)


def test_fid_shortcut_equals_the_full_formula():
    pytest.importorskip("torchmetrics")
    import comparison_metrics as cm
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(60, 2048)).astype(np.float32), rng.normal(0.1, 1.1, size=(60, 2048)).astype(np.float32)
    assert cm.fid(a, b) == pytest.approx(cm.fid_torchmetrics(a, b), rel=1e-5)
