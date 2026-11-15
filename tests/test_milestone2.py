"""Milestone 2 regression checks (CPU only, no model weights needed).

Run from the repository root:  python -m pytest tests
They check the experiment configuration, the analysis functions and that every
number quoted in the Milestone 2 documents follows from the committed logs.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project" / "scripts"))
import noise_schedule_experiment as exp  # noqa: E402

RESULTS = ROOT / "results"
NOISE = RESULTS / "noise_schedule"
have_noise_results = pytest.mark.skipif(not (NOISE / "verification.json").exists(),
                                        reason="noise-schedule run not committed yet")


# ----------------------------------------------------------------------------- configuration

def test_configs_are_unique_and_cover_the_plan():
    ids = [c.config_id for c in exp.CONFIGS]
    assert len(ids) == len(set(ids)) == 17
    grid = {(c.sampler, c.steps) for c in exp.CONFIGS if c.experiment == "sampler_steps"}
    assert grid == {(s, n) for s in ("ddpm", "ddim", "pndm", "dpmpp_2m") for n in (10, 25, 50)}
    assert exp.CONFIG_BY_ID[exp.REFERENCE].steps == 100 and exp.BASELINE in exp.CONFIG_BY_ID


def test_scheduler_overrides_take_effect():
    base = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                skip_prk_steps=True, set_alpha_to_one=False, steps_offset=1, clip_sample=False,
                timestep_spacing="leading", prediction_type="epsilon")
    karras = exp.make_scheduler(base, exp.CONFIG_BY_ID["dpmpp_2m_25_karras"])
    assert karras.config.use_karras_sigmas is True
    trailing = exp.make_scheduler(base, exp.CONFIG_BY_ID["ddim_25_trailing"])
    leading = exp.make_scheduler(base, exp.CONFIG_BY_ID["ddim_25"])
    trailing.set_timesteps(25)
    leading.set_timesteps(25)
    assert trailing.timesteps[0] == 999 and leading.timesteps[0] == 961
    linear = exp.make_scheduler(base, exp.CONFIG_BY_ID["ddim_25_linear"])
    cosine = exp.make_scheduler(base, exp.CONFIG_BY_ID["ddim_25_cosine"])
    trained = exp.make_scheduler(base, exp.CONFIG_BY_ID["ddim_25"])
    assert linear.config.beta_schedule == "linear" and cosine.config.beta_schedule == "squaredcos_cap_v2"
    assert not np.allclose(linear.alphas_cumprod, trained.alphas_cumprod)
    assert not np.allclose(cosine.alphas_cumprod, trained.alphas_cumprod)


def test_prompts_are_the_guidance_sweep_validation_prompts():
    prompts = exp.load_prompts()
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv").set_index("pair_id")
    assert len(prompts) == 16
    assert manifest.loc[prompts.pair_id, "split"].eq("validation").all()
    guidance = pd.read_csv(RESULTS / "guidance_scale" / "run_metrics.csv")
    sweep = guidance.loc[guidance.phase.eq("sweep"), ["prompt_id", "pair_id", "prompt"]].drop_duplicates()
    merged = prompts.merge(sweep, on=["prompt_id", "pair_id", "prompt"])
    assert len(merged) == 16
    assert set(exp.DISPLAY_PROMPTS) <= set(prompts.prompt_id)


# ----------------------------------------------------------------------------- analysis functions

def _toy_logs():
    rows = []
    for p in ("a", "b"):
        for s in (1, 2, 3):
            rows.append(dict(config_id="pndm_25", prompt_id=p, seed=s, clip_cosine=0.30, safety_flag=False, blank=False))
            rows.append(dict(config_id="ddim_25", prompt_id=p, seed=s, clip_cosine=0.32, safety_flag=False, blank=False))
    return pd.DataFrame(rows)


def test_paired_difference_and_exclusions():
    logs = _toy_logs()
    paired = exp.paired_vs_baseline(logs, n_boot=200).set_index("config_id")
    assert paired.loc["ddim_25", "mean_clip_difference"] == pytest.approx(0.02)
    assert paired.loc["pndm_25", "mean_clip_difference"] == 0
    logs.loc[0, "safety_flag"] = True  # a blocked image leaves its pair out
    assert len(exp.valid(logs)) == len(logs) - 1


def test_diversity_is_mean_pairwise_distance():
    e = np.eye(3, dtype=np.float32)
    g = pd.DataFrame(dict(prompt_id="a", seed=[1, 2, 3], config_id="x"))
    feats = {exp.image_key("a", s, "x"): e[i] for i, s in enumerate((1, 2, 3))}
    assert exp.diversity(g, feats) == pytest.approx(1.0)


# ----------------------------------------------------------------------------- committed noise-schedule results

@have_noise_results
def test_noise_schedule_run_is_complete_and_consistent():
    logs = pd.read_csv(NOISE / "run_metrics.csv")
    proto = json.loads((NOISE / "protocol.json").read_text())
    assert proto["protocol_sha256"] == exp.protocol()["protocol_sha256"]
    assert len(logs) == 16 * 3 * 17
    assert not logs.duplicated(["config_id", "prompt_id", "seed"]).any()
    assert logs.groupby(["prompt_id", "seed"]).noise_sha256.nunique().eq(1).all()
    assert logs.protocol_sha256.eq(proto["protocol_sha256"]).all()
    assert logs.guidance_scale.eq(7.5).all()
    ref = logs.loc[logs.config_id.eq(exp.REFERENCE)]
    assert np.allclose(ref.ref_latent_rmse, 0) and np.allclose(ref.ref_image_cosine, 1, atol=1e-5)
    verification = json.loads((NOISE / "verification.json").read_text())
    assert verification["completed_images"] == len(logs)
    assert verification["evaluation_split_used"] is False


@have_noise_results
def test_noise_schedule_tables_follow_from_logs():
    logs, features, diags = exp.load_results()
    assert set(features) == {exp.image_key(r.prompt_id, r.seed, r.config_id) for r in logs.itertuples()}
    summary = exp.summarize(logs, features)
    committed = pd.read_csv(NOISE / "summary.csv")
    pd.testing.assert_frame_equal(summary.reset_index(drop=True), committed, check_dtype=False, atol=1e-9)
    paired = exp.paired_vs_baseline(logs)
    pd.testing.assert_frame_equal(paired, pd.read_csv(NOISE / "paired_vs_pndm25.csv"), check_dtype=False, atol=1e-9)
    # every step of every batch has a diagnostics row
    calls = logs.drop_duplicates(["config_id", "prompt_id"]).set_index(["config_id", "prompt_id"]).unet_calls
    per_batch = diags.groupby(["config_id", "prompt_id"]).step.max()
    assert per_batch.sort_index().equals(calls.sort_index().rename("step"))
    assert diags.groupby(["config_id", "prompt_id", "seed"]).rel_distance_to_final.last().abs().max() < 1e-6


# ----------------------------------------------------------------------------- teammates' committed logs quoted in the summary

def test_integration_logs_match_quoted_numbers():
    runs = pd.read_csv(RESULTS / "run_logs.csv")
    summary = json.loads((RESULTS / "summary.json").read_text())
    checks = pd.read_csv(RESULTS / "compatibility_checks.csv")
    assert len(runs) == summary["completed_generations"] == 48
    assert checks.identical_pixels.all() and len(checks) == 20
    assert runs.runtime_seconds.sum() == pytest.approx(summary["total_measured_inference_seconds"])
    assert runs.runtime_seconds.mean() == pytest.approx(4.29, abs=0.005)
    assert runs.peak_allocated_mib.max() == pytest.approx(3257.87, abs=0.01)


def test_guidance_logs_match_quoted_numbers():
    g = pd.read_csv(RESULTS / "guidance_scale" / "run_metrics.csv")
    assert len(g) == 1044 and g.phase.value_counts().to_dict() == {"confirmation": 756, "sweep": 288}
    assert int(g.safety_flag.sum()) == 1
    c = g.loc[g.phase.eq("confirmation")]
    bad = c.loc[c.safety_flag | c.all_black, "prompt_id"].unique()
    c = c.loc[~c.prompt_id.isin(bad)]
    assert c.prompt_id.nunique() == 83
    means = c.groupby("guidance_scale").clip_cosine.mean().round(4).to_dict()
    assert means == {5.0: 0.3134, 7.5: 0.3150, 15.0: 0.3163}
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv").set_index("pair_id")
    assert manifest.loc[g.pair_id.unique(), "split"].eq("validation").all()
