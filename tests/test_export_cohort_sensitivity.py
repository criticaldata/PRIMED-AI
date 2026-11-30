"""The D07 generator reproduces the committed cohort_sensitivity.json from its own inputs.

No BigQuery: the funnels, coverage counts and pair tables are rebuilt from the committed
aggregate numbers, so this checks the script's arithmetic, stage mapping and schema against
the published file. It cannot check the SQL against the live tables.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from build_cohort import funnel_stages
from export_cohort_sensitivity import (
    _stage_label,
    assemble,
    diff_json,
    embedding_coverage,
    release_drift,
)

COMMITTED = Path(__file__).resolve().parents[1] / "docs/results/cohort_sensitivity.json"


def _funnel(common, pair_stage, final_stage):
    stages = [*common, pair_stage, final_stage]
    return pd.DataFrame(
        [
            {
                "stage": f"{i + 1}. {stage.get('stage', 'scenario stage')}",
                "n_studies": stage["n_studies"],
                "n_subjects": stage["n_subjects"],
                "excluded_studies": stage["excluded_studies"],
            }
            for i, stage in enumerate(stages)
        ]
    )


def _inputs_from(committed):
    funnels, coverage = {}, {}
    for scenario in committed["scenarios"]:
        blocks = [v for v in scenario.values() if isinstance(v, dict)]
        funnels[scenario["scenario"]] = _funnel(committed["common_funnel"], *blocks)
        coverage[scenario["scenario"]] = {
            "n_rows": blocks[1]["n_studies"],
            "echo_embedding_rows": scenario["echo_embedding_rows"],
            "ecg_embedding_rows": scenario["ecg_embedding_rows"],
            "both_embedding_rows": scenario["both_embedding_rows"],
        }
    return funnels, coverage


def test_reproduces_committed_artifact():
    committed = json.loads(COMMITTED.read_text())
    funnels, coverage = _inputs_from(committed)
    drift_counts = committed["release_drift"]
    local = pd.DataFrame(
        {
            "echo_study_id": range(drift_counts["corrected_local_manifest_rows"]),
            "ecg_study_id": range(drift_counts["corrected_local_manifest_rows"]),
        }
    )
    live = local.head(drift_counts["live_24h_rows"]).rename(
        columns={"ecg_study_id": "ecg_record_id"}
    )
    sources = committed["sources"]
    safety = committed["query_safety"]

    result = assemble(
        run_date=committed["run_date"],
        funnels=funnels,
        coverage=coverage,
        drift=release_drift(live, local),
        echo_inventory=sources["echo_embedding_inventory"],
        ecg_inventory=sources["ecg_embedding_inventory"],
        estimate_gib_per_scenario=safety["estimate_gib_per_scenario"],
        max_gib_per_query=float(safety["max_gib_per_query"]),
        max_gib_preflight_total=float(safety["max_gib_preflight_total"]),
    )

    assert diff_json(committed, result) == []


@pytest.mark.parametrize("pair_by", ["window", "admission"])
def test_committed_stage_names_are_build_cohort_labels(pair_by):
    committed = json.loads(COMMITTED.read_text())
    labels = [_stage_label(label) for _, label in funnel_stages(pair_by)[:5]]
    assert labels == [stage["stage"] for stage in committed["common_funnel"]]


def test_refuses_when_fetched_rows_disagree_with_funnel():
    committed = json.loads(COMMITTED.read_text())
    funnels, coverage = _inputs_from(committed)
    coverage["window_48h"]["n_rows"] -= 1
    with pytest.raises(ValueError, match="window_48h: fetched"):
        assemble(
            run_date="x",
            funnels=funnels,
            coverage=coverage,
            drift={},
            echo_inventory={},
            ecg_inventory={},
            estimate_gib_per_scenario=0.0,
            max_gib_per_query=25.0,
            max_gib_preflight_total=100.0,
        )


def test_refuses_when_shared_stages_differ():
    committed = json.loads(COMMITTED.read_text())
    funnels, coverage = _inputs_from(committed)
    funnels["same_admission"].loc[2, "n_studies"] += 1
    with pytest.raises(ValueError, match="shared funnel stages differ"):
        assemble(
            run_date="x",
            funnels=funnels,
            coverage=coverage,
            drift={},
            echo_inventory={},
            ecg_inventory={},
            estimate_gib_per_scenario=0.0,
            max_gib_per_query=25.0,
            max_gib_preflight_total=100.0,
        )


def test_release_drift_counts_changed_pairs_and_new_studies():
    local = pd.DataFrame({"echo_study_id": [1, 2, 3], "ecg_study_id": [10, 20, 30]})
    live = pd.DataFrame({"echo_study_id": [1, 2, 4], "ecg_record_id": [10, 21, 40]})
    drift = release_drift(live, local)
    assert drift["shared_echo_studies"] == 2
    assert drift["identical_echo_ecg_pairs"] == 1
    assert drift["shared_echo_studies_with_changed_ecg_pair"] == 1
    assert drift["old_only_echo_studies"] == 1
    assert drift["live_only_echo_studies"] == 1
    assert "differs" in drift["interpretation"]


def test_embedding_coverage_matches_on_subject_and_study():
    rows = pd.DataFrame(
        {"subject_id": [1, 1, 2], "echo_study_id": [10, 11, 20], "ecg_record_id": [5, 6, 7]}
    )
    echo = pd.DataFrame({"subject_id": [1, 2], "echo_study_id": [10, 20]})
    # ECG record 7 exists but under another subject, so it must not count.
    ecg = pd.DataFrame({"subject_id": [1, 1, 3], "ecg_study_id": [5, 6, 7]})
    assert embedding_coverage(rows, echo, ecg) == {
        "n_rows": 3,
        "echo_embedding_rows": 2,
        "ecg_embedding_rows": 2,
        "both_embedding_rows": 1,
    }


def test_diff_json_reports_leaf_paths():
    assert diff_json({"a": {"b": [1, 2]}}, {"a": {"b": [1, 3]}}) == ["a.b[1]: committed 2, new 3"]
