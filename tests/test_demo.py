"""Milestone 4 demo: the saved fallback images match their log, and the demo prompts are new."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project" / "scripts"))
import demo  # noqa: E402


def test_demo_prompts_are_not_dataset_captions():
    captions = set(pd.read_csv(ROOT / "data" / "manifest.csv").caption.str.lower().str.strip())
    for shot in demo.SHOTS:
        assert shot.prompt.lower().strip() not in captions, shot.prompt


def test_shots_are_unique_and_use_the_chosen_setting_unless_varied():
    ids = [s.shot_id for s in demo.SHOTS]
    assert len(ids) == len(set(ids))
    for shot in demo.SHOTS:
        changed = {k for k, v in demo.CHOSEN.items() if getattr(shot, k) != v}
        allowed = {"chosen": set(), "seeds": set(), "failures": set(), "preview": {"steps"},
                   "guidance": {"guidance"}, "text_weight": {"text_weight"}}[shot.group]
        assert changed <= allowed, (shot.shot_id, changed)
        assert 0.0 <= shot.text_weight <= 1.0


def test_saved_images_cover_every_shot_and_match_the_log():
    log = pd.read_csv(ROOT / "results" / "demo" / "samples.csv")
    assert list(log.shot_id) == [s.shot_id for s in demo.SHOTS]
    for row in log.itertuples():
        shot = demo.SHOT_BY_ID[row.shot_id]
        assert (row.prompt, row.seed, row.steps, row.guidance, row.text_weight) == \
            (shot.prompt, shot.seed, shot.steps, shot.guidance, shot.text_weight)
        assert demo.sha256_file(ROOT / row.image_path) == row.image_sha256
        assert not row.all_black


def test_saved_mode_runs_without_the_model():
    results = demo.run_shots(["fox_final", "lighthouse_w0"], pipe=None)
    assert [r.source for _, r in results] == ["saved", "saved"]
    assert all(r.image.size == (512, 512) for _, r in results)


def test_demo_uses_the_evaluated_scheduler_and_model():
    env = json.loads((ROOT / "results" / "demo" / "environment.json").read_text())
    m3 = json.loads((ROOT / "results" / "milestone03_comparison" / "protocol.json").read_text())
    assert env["revision"] == m3["revision"] and env["model"] == m3["model"]
    assert env["scheduler_settings"] == m3["dpmpp_settings"]
    assert env["negative_prompt"] == "" and env["safety_checker"] is True
