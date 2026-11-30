"""The E12 generator's assembly, attention readout and cohort check. No real data needed.

The round-trip test feeds the committed numbers back through ``assemble`` and checks the
schema, decision and rationale come out identical. It cannot check that a rerun on the real
manifests reproduces the metrics. That needs the data and ``--check``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from export_cohort_sensitivity import diff_json
from export_pooling_ablation import (
    assemble,
    attention_stats,
    clip_count_stats,
    same_cohort,
)

from primed_ai.probes.cross_attn import CrossAttnFusedProbe, fused_probe_loader

COMMITTED = Path(__file__).resolve().parents[1] / "docs/results/pooling_ablation.json"


def _summary(metrics, regime, fused_n):
    v = metrics
    return {
        "ecg": {"splits": {"val": {"ridge_mae": v["ecg_ridge_mae"][regime]}}},
        "echo": {"val": {"attentive": v["echo_attentive"][regime]}},
        "concat": {"val": v["concat"][regime]},
        "fused": {"val": {"full": v["fused_full"][regime]}, "n": fused_n},
    }


def _meta(control, provenance):
    return {
        "git_sha": control["repo_git_sha"],
        "seed": control["seed"],
        "epochs": control["epochs"],
        "fusion_dim": control["fusion_dim"],
        "manifest_sha256": provenance["manifest_sha256"],
        "echo_tokens_are_clip_level": provenance["echo_tokens_are_clip_level"],
        "checkpoint_sha256": {"fused": provenance["fused_checkpoint_sha256"]},
    }


def _inputs(committed):
    control = committed["experimental_control"]
    metrics = committed["validation_metrics"]
    fused_n = control["fused_rows_after_nonfinite_filter"]
    cohort = pd.DataFrame({"split": [s for s, n in control["splits"].items() for _ in range(n)]})
    attention = {
        k: v for k, v in committed["ecg_to_echo_attention_on_validation"].items() if k != "method"
    }
    return dict(
        pooled_summary=_summary(metrics, "pooled", fused_n),
        pooled_meta=_meta(control, committed["provenance"]["pooled"]),
        clip_summary=_summary(metrics, "clip16", fused_n),
        clip_meta=_meta(control, committed["provenance"]["clip16"]),
        cohort=cohort,
        same_cohort_and_ecg=True,
        clip_stats=committed["clip_construction"]["source_n_echo_clips"],
        source_echo_studies=committed["clip_construction"]["source_echo_studies"],
        max_clips=committed["clip_construction"]["max_clips"],
        attention=attention,
        manifest_labels={k: v["manifest"] for k, v in committed["provenance"].items()},
    )


def test_reproduces_committed_artifact_from_its_inputs():
    committed = json.loads(COMMITTED.read_text())
    assert diff_json(committed, assemble(**_inputs(committed))) == []


def test_clip_wins_when_its_fused_mae_is_lower():
    committed = json.loads(COMMITTED.read_text())
    inputs = _inputs(committed)
    inputs["clip_summary"]["fused"]["val"]["full"] = {"mae": 10.0, "ef40_auroc": 0.8}
    result = assemble(**inputs)
    assert result["decision"]["canonical_regime"] == "clip16"
    assert result["decision"]["clip16_minus_pooled_mae"] == round(10.0 - 10.4499, 4)


@pytest.mark.parametrize(
    "change",
    [
        ("pooled_meta", "seed", 7),
        ("clip_meta", "git_sha", "other"),
        ("clip_meta", "echo_tokens_are_clip_level", False),
    ],
)
def test_refuses_runs_that_are_not_a_controlled_pair(change):
    inputs = _inputs(json.loads(COMMITTED.read_text()))
    which, field, value = change
    inputs[which][field] = value
    with pytest.raises(ValueError):
        assemble(**inputs)


def test_refuses_when_cohorts_differ():
    inputs = _inputs(json.loads(COMMITTED.read_text()))
    inputs["same_cohort_and_ecg"] = False
    with pytest.raises(ValueError, match="cohort"):
        assemble(**inputs)


def _manifest(ecg_shift=0.0):
    return pd.DataFrame(
        {
            "subject_id": [1, 2],
            "echo_study_id": [10, 20],
            "ecg_study_id": [100, 200],
            "lvef": [30.0, 60.0],
            "split": ["train", "val"],
            "ecg_embedding": [np.array([0.1, 0.2]), np.array([0.3, 0.4 + ecg_shift])],
        }
    )


def test_same_cohort_detects_changed_ecg_vectors_and_ignores_row_order():
    base = _manifest()
    assert same_cohort(base, base.iloc[::-1].reset_index(drop=True))
    assert not same_cohort(base, _manifest(ecg_shift=1e-3))
    relabelled = base.copy()
    relabelled.loc[0, "split"] = "test"
    assert not same_cohort(base, relabelled)


def test_clip_count_stats():
    stats = clip_count_stats(pd.Series([1, 16, 20, 30]), 16)
    assert stats["min"] == 1 and stats["max"] == 30 and stats["median"] == 18
    assert stats["studies_with_at_least_16_clips"] == 3
    assert stats["studies_with_fewer_than_16_clips"] == 1


def _loader(echo_tokens):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "echo_tokens": echo_tokens,
            "ecg_tokens": [np.tile(rng.normal(size=8), (4, 1)) for _ in echo_tokens],
            "lvef": 50.0,
            "ef_le_40": False,
        }
    )
    return fused_probe_loader(frame, embed_dim=8, batch_size=4)


def test_attention_is_exactly_uniform_on_tiled_pooled_tokens():
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    model = CrossAttnFusedProbe(8)
    tokens = [np.tile(rng.normal(size=8), (8, 1)) for _ in range(5)]
    stats = attention_stats(model, _loader(tokens), clip_level=False)
    assert stats["examples"] == 5
    assert stats["valid_echo_tokens"] == {"min": 8, "median": 8, "max": 8}
    assert stats["mean_weight_range"] == pytest.approx(0.0, abs=1e-6)
    assert "examples_with_more_than_one_echo_token" not in stats


def test_attention_on_distinct_clips_ignores_padding():
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    model = CrossAttnFusedProbe(8)
    tokens = [rng.normal(size=(n, 8)) * 5 for n in (1, 3, 6, 6)]
    stats = attention_stats(model, _loader(tokens), clip_level=True)
    assert stats["valid_echo_tokens"] == {"min": 1, "median": 4.5, "max": 6}
    assert stats["examples_with_more_than_one_echo_token"] == 3
    assert stats["mean_weight_range"] > 0
    assert stats["max_weight_range"] <= 1.0
