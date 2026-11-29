"""Unit tests for the D10 valve label audit (#92) — no BigQuery."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from audit_valve_labels import (
    GRADE_FIELDS,
    NUM_FIELDS,
    PIVOT_FIELDS,
    TEXT_FIELDS,
    build_structured_sql,
    build_video_sql,
    check_one_row_per_field,
    field_inventory,
    label_studies,
    tally,
)

ARTIFACT = Path(__file__).resolve().parents[1] / "docs" / "results" / "valve_label_audit.json"


def _studies(rows: list[dict]) -> pd.DataFrame:
    """Study rows in the shape the structured query returns; unset fields are blank."""
    columns = ["subject_id", "measurement_id", *GRADE_FIELDS, *TEXT_FIELDS, *NUM_FIELDS]
    df = pd.DataFrame([{c: r.get(c, np.nan) for c in columns} for r in rows])
    df["measurement_id"] = range(len(df))
    df["subject_id"] = [r.get("subject_id", i) for i, r in enumerate(rows)]
    for f in GRADE_FIELDS + TEXT_FIELDS:
        df[f] = df[f].astype(object)
    for f in PIVOT_FIELDS:
        df[f"row_{f}"] = 1
    return df


def test_recorded_grade_decides_aortic_stenosis():
    df = label_studies(
        _studies(
            [
                {"aortic_stenosis": "Severe (<1.0cm2)", "av_pk_vel": 1.0},
                {"aortic_stenosis": "Mod to severe (0.8-1.0cm2)"},
                # a mild grade stays negative even with a high velocity
                {"aortic_stenosis": "Mild (>1.5cm2)", "av_pk_vel": 3.5},
                {"aortic_stenosis": "None, incr vel high output", "av_pk_vel": 3.2},
            ]
        )
    )
    assert df["as_grade"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert df["as_rule"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert df["as_grade_severe"].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_blank_grade_falls_back_to_doppler_on_native_valves():
    df = label_studies(
        _studies(
            [
                {"av_pk_vel": 3.2},  # velocity criterion
                {"av_pk_vel": 1.5},  # measured, no criterion met
                {},  # nothing recorded
                {"av_pk_vel": 4.0, "av_leaflets": "Bioprosthesis"},  # prosthesis
                {"av_pk_vel": 4.0, "avr_structure1": "Well seated"},  # prosthesis
                {"av_pk_vel": 0.0, "av_mean_grad": 25.0},  # zero velocity = not recorded
                {"av_pk_vel": 55.0},  # out of range = not recorded
            ]
        )
    )
    assert df["as_grade"].isna().all()
    expected = [1.0, 0.0, np.nan, np.nan, np.nan, 1.0, np.nan]
    np.testing.assert_array_equal(df["as_rule"].to_numpy(), np.array(expected))
    # the comparison convention reads every blank as negative
    assert (df["as_blank_neg"] == 0.0).all()


def test_ungraded_stenosis_stays_missing_whatever_was_measured():
    """The lab saw stenosis or could not exclude it; a low velocity is not a negative."""
    df = label_studies(
        _studies(
            [
                {"aortic_stenosis": "Present - not quantified", "av_pk_vel": 1.8},
                {"aortic_stenosis": "Cannot exclude", "av_pk_vel": 2.0, "av_mean_grad": 8.0},
                {"aortic_stenosis": "Present - not quantified", "av_area_continuity": 1.2},
                {"aortic_stenosis": "Cannot exclude"},
            ]
        )
    )
    assert df["as_grade"].isna().all()
    assert df["as_rule"].isna().all()
    assert tally(df)["aortic_stenosis"]["n_ungraded_present"] == 4
    assert tally(df)["aortic_stenosis"]["grade_then_doppler_rule_mod_or_greater"]["n_labelled"] == 0


def test_two_rows_for_one_field_stop_the_audit():
    df = _studies([{"aortic_stenosis": "Severe (<1.0cm2)"}, {"av_pk_vel": 3.2}, {}])
    check_one_row_per_field(df)  # one row each: passes

    df.loc[0, "row_aortic_stenosis"] = 2  # e.g. "Mild" and "Severe": MAX() would keep "Severe"
    df.loc[1, "row_av_pk_vel"] = 3
    with pytest.raises(ValueError, match="aortic_stenosis.*av_pk_vel"):
        check_one_row_per_field(df)


def test_regurgitation_grades_and_ungraded_values():
    df = label_studies(
        _studies(
            [
                {"mitral_regurg": "Mod [2+]", "tricuspid_regurg": "Severe [4+]"},
                {"mitral_regurg": "Mild-moderate (1-2+)", "tricuspid_regurg": "Mild-mod [1-2+]"},
                {"mitral_regurg": "Severe (4+)", "tricuspid_regurg": "Physiologic"},
                {
                    "mitral_regurg": "Present, can't qualify",
                    "tricuspid_regurg": "Present, can't qualify",
                },
                {},
            ]
        )
    )
    np.testing.assert_array_equal(df["mr"].to_numpy(), np.array([1.0, 0.0, 1.0, np.nan, np.nan]))
    np.testing.assert_array_equal(df["tr"].to_numpy(), np.array([1.0, 0.0, 0.0, np.nan, np.nan]))
    np.testing.assert_array_equal(
        df["mr_severe"].to_numpy(), np.array([0.0, 0.0, 1.0, np.nan, np.nan])
    )
    np.testing.assert_array_equal(
        df["tr_severe"].to_numpy(), np.array([1.0, 0.0, 0.0, np.nan, np.nan])
    )


def test_unknown_grade_stops_the_audit():
    with pytest.raises(ValueError, match="mitral_regurg"):
        label_studies(_studies([{"mitral_regurg": "A grade from a later release"}]))


def test_tally_counts_studies_and_patients():
    df = label_studies(
        _studies(
            [
                {"subject_id": 1, "mitral_regurg": "Mod [2+]", "tricuspid_regurg": "Trivial"},
                {"subject_id": 1, "mitral_regurg": "Severe (4+)", "tricuspid_regurg": "Trivial"},
                {"subject_id": 2, "mitral_regurg": "Trivial", "av_pk_vel": 3.4},
                {"subject_id": 3, "av_leaflets": "Mechanical", "mv_leaflets": "MitraClip"},
            ]
        )
    )
    out = tally(df)
    assert out["n_studies"] == 4 and out["n_subjects"] == 3
    mr = out["mitral_regurgitation"]["mod_or_greater"]
    assert (mr["n_labelled"], mr["n_positive"], mr["n_positive_subjects"]) == (3, 2, 1)
    assert mr["prevalence_among_labelled"] == round(2 / 3, 4)
    assert out["mitral_regurgitation"]["n_mitral_prosthesis_ring_or_clip"] == 1
    rule = out["aortic_stenosis"]["grade_then_doppler_rule_mod_or_greater"]
    assert (rule["n_labelled"], rule["n_positive"]) == (1, 1)
    assert out["aortic_stenosis"]["grade_field_only_mod_or_greater"]["n_labelled"] == 0
    assert out["aortic_stenosis"]["n_aortic_prosthesis"] == 1
    assert out["all_three_labelled"]["n"] == 0
    assert tally(df.iloc[0:0], unit="rows") == {"n_rows": 0, "n_subjects": 0}


def test_field_inventory_flags_implausible_numbers():
    df = _studies(
        [
            {"aortic_stenosis": "Minimal", "tr_velocity": 2.5},
            {"tr_velocity": 55.0},
            {"tr_velocity": 0.0},
            {},
        ]
    )
    inv = field_inventory(df)
    assert inv["n_tte_studies"] == 4
    assert inv["fields"]["aortic_stenosis"]["values"] == {"Minimal": 1}
    tr = inv["fields"]["tr_velocity"]
    assert tr["n_studies_non_blank"] == 3
    assert tr["n_zero"] == 1 and tr["n_outside_plausible_range"] == 2
    assert inv["fields"]["mv_ero"]["n_studies_non_blank"] == 0


def test_sql_is_study_level_and_tte_only():
    structured = build_structured_sql()
    assert "test_type = 'tte'" in structured
    assert "GROUP BY 1, 2" in structured
    assert "physionet-data.mimiciv_echo.structured_measurement" in structured
    video = build_video_sql()
    assert "PARTITION BY study_id" in video
    # a row with no measurement link sorts last, so it cannot win the per-study pick
    assert "ORDER BY measurement_id IS NULL, measurement_id" in video
    for field in PIVOT_FIELDS:
        assert f"AS row_{field}" in structured
    assert "physionet-data.mimiciv_echo.echo_study_list" in video


def test_committed_artifact_is_aggregate_only():
    payload = json.loads(ARTIFACT.read_text())
    banned = {"subject_id", "study_id", "measurement_id", "echo_study_id", "hadm_id", "note_id"}

    def keys(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k
                yield from keys(v)
        elif isinstance(node, list):
            for item in node:
                yield from keys(item)

    assert banned.isdisjoint(set(keys(payload)))
    paired = payload["coverage_primed_ai_paired_cohort_live_rebuild"]["window_24h"]
    assert paired["n_rows"] == 1180
    mr = paired["mitral_regurgitation"]["mod_or_greater"]
    assert mr["n_positive"] <= mr["n_labelled"] <= paired["n_rows"]
