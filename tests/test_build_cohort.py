"""Unit tests for cohort builder helpers (D01, D02, D05) — no BigQuery."""

import json

import numpy as np
import pandas as pd
from build_cohort import (
    AGE_BAND_LABELS,
    LVEF_EXCLUDED_BOUNDS,
    LVEF_LABEL_FORMS,
    LVEF_PRIORITY,
    LVEF_RANGE_BOUND,
    add_age_bands,
    add_lvef_range_columns,
    build_cte_sql,
    build_funnel_sql,
    estimate_query_bytes,
    funnel_stages,
    run_funnel,
    write_cohort_summary,
    write_demographics_coverage,
    write_flowchart,
)
from run_cohort_sensitivity import summarize_sensitivity


def test_funnel_stages_window_mode():
    stages = funnel_stages("window", require_admission=True)
    labels = [s[1] for s in stages]
    assert labels[0].startswith("1.")
    assert any("ECG within window" in x for x in labels)
    assert any("admission" in x.lower() for x in labels)
    # the #75 exclusion is a visible funnel step, not a silent drop
    assert any("range bounds excluded" in x for x in labels)


def test_funnel_stages_admission_mode():
    stages = funnel_stages("admission")
    labels = [s[1] for s in stages]
    assert any("same admission" in x for x in labels)


def test_lvef_priority_excludes_range_upper_bounds():
    assert LVEF_PRIORITY[0] == "lvef"
    assert not any(m.endswith("_upper") for m in LVEF_PRIORITY)
    assert LVEF_EXCLUDED_BOUNDS == ("lvef_upper", "rest_lvef_upper")


def test_cte_sql_keeps_upper_bounds_out_of_the_label_chain():
    kept = ", ".join(f"'{m}'" for m in LVEF_PRIORITY)
    for pair_by in ("window", "admission"):
        sql = build_cte_sql(24, 24, 0, 100, require_admission=True, pair_by=pair_by)
        # chain membership is exactly the kept list, and the cohort path
        # filters on it; the bounds enter only as counted candidates
        assert f"measurement IN ({kept}) AS accepted" in sql
        assert "WHERE accepted" in sql
        for m in LVEF_EXCLUDED_BOUNDS:
            assert f"'{m}'" in sql


def test_cte_sql_carries_the_range_bound_beside_the_label():
    for pair_by in ("window", "admission"):
        sql = build_cte_sql(24, 24, 0, 100, require_admission=True, pair_by=pair_by)
        # read from the same measurement, only for the field it bounds, after the
        # label chain has already been decided
        assert "lvef_bounds AS" in sql
        assert "ON b.measurement_id = a.measurement_id" in sql
        for label, bound in LVEF_RANGE_BOUND.items():
            assert f"WHEN '{label}' THEN '{bound}'" in sql
        assert "b.bound_value AS lvef_upper_recorded" in sql
        # missing / non-numeric bounds are filtered before the one-per-field pick
        bounds = sql.split("lvef_bounds AS (")[1].split("\n),")[0]
        assert bounds.index("WHERE bound_value IS NOT NULL") < bounds.index("QUALIFY")
        final = sql.split("final AS (")[1]
        assert "p.lvef_upper_recorded" in final
        assert "p.lvef_value AS lvef," in final  # the label is still the low end


def test_range_bound_never_feeds_the_label_chain():
    assert set(LVEF_RANGE_BOUND.values()) == set(LVEF_EXCLUDED_BOUNDS)
    assert set(LVEF_RANGE_BOUND) <= set(LVEF_PRIORITY)


def _range_frame():
    rows = [
        # (lvef, source, recorded bound) -> (lvef_upper, form)
        (40.0, "lvef", 45.0),  # "40-45%"
        (55.0, "lvef", 100.0),  # ">55%"
        (50.0, "lvef", 50.0),  # single value written in both fields
        (60.0, "lvef", np.nan),  # single value, no bound
        (38.0, "biplane_lvef", np.nan),  # measured
        (31.0, "lvef_3d", np.nan),  # measured
        (45.0, "lvef", 40.0),  # bound below the label
        (30.0, "lvef", 456.0),  # bound above 100
        (40.0, "rest_lvef", 50.0),  # stress protocol rest phase, "40-50%"
    ]
    lvef, source, bound = zip(*rows)
    return pd.DataFrame(
        {
            "subject_id": range(len(rows)),
            "lvef": lvef,
            "lvef_measurement": source,
            "ef_le_40": [v <= 40 for v in lvef],
            "lvef_upper_recorded": bound,
        }
    )


def test_add_lvef_range_columns_reads_each_label_form():
    df = _range_frame()
    before = df[["lvef", "ef_le_40"]].copy()
    add_lvef_range_columns(df)

    assert df["lvef_label_form"].tolist() == [
        "closed_range",
        "open_range",
        "single_value",
        "single_value",
        "measured",
        "measured",
        "invalid_bound",
        "invalid_bound",
        "closed_range",
    ]
    upper = df["lvef_upper"].tolist()
    assert upper[0] == 45.0 and upper[1] == 100.0 and upper[8] == 50.0
    assert all(np.isnan(upper[i]) for i in (2, 3, 4, 5, 6, 7))
    # the raw SQL column is consumed and the label is untouched
    assert "lvef_upper_recorded" not in df
    pd.testing.assert_frame_equal(df[["lvef", "ef_le_40"]], before)
    assert set(df["lvef_label_form"]) <= set(LVEF_LABEL_FORMS)


def test_lvef_upper_is_missing_exactly_when_the_label_is_not_a_range():
    # the #117 annotation package reads any non-missing lvef_upper as "low end of a range"
    df = add_lvef_range_columns(_range_frame())
    is_range = df["lvef_label_form"].isin(["closed_range", "open_range"])
    assert (df["lvef_upper"].notna() == is_range).all()
    assert (df.loc[is_range, "lvef_upper"] > df.loc[is_range, "lvef"]).all()


def test_add_lvef_range_columns_without_a_bound_column():
    df = pd.DataFrame({"lvef": [35.0, 60.0], "lvef_measurement": ["lvef", "biplane_lvef"]})
    add_lvef_range_columns(df)
    assert df["lvef_label_form"].tolist() == ["single_value", "measured"]
    assert df["lvef_upper"].isna().all()


def test_write_cohort_summary_counts_label_forms(tmp_path):
    df = add_lvef_range_columns(_range_frame())
    summary = write_cohort_summary(df, tmp_path / "s.json", lvef_min=0, lvef_max=100)
    assert summary["lvef_label_form"] == {
        "single_value": 2,
        "closed_range": 2,
        "open_range": 1,
        "measured": 2,
        "invalid_bound": 2,
    }
    assert summary["drop_rules"]["range_upper_bounds_carried_as"].startswith("lvef_upper")


def test_add_age_bands():
    df = pd.DataFrame({"age": [25, 45, 91, None]})
    add_age_bands(df)
    assert str(df.loc[0, "age_band"]) == "18-39"
    assert str(df.loc[2, "age_band"]) == "90+"
    assert pd.isna(df.loc[3, "age_band"])
    assert len(AGE_BAND_LABELS) == 6


def test_write_cohort_summary(tmp_path):
    cohort = pd.DataFrame(
        {
            "subject_id": [1, 1, 2],
            "lvef": [55.0, 35.0, 60.0],
            "ef_le_40": [False, True, False],
        }
    )
    path = tmp_path / "summary.json"
    summary = write_cohort_summary(cohort, path, lvef_min=0, lvef_max=100)
    assert summary["n_rows"] == 3
    assert summary["lvef"]["n_missing"] == 0
    assert summary["ef_le_40"]["n_positive"] == 1
    assert summary["drop_rules"]["range_upper_bounds_excluded"] == list(LVEF_EXCLUDED_BOUNDS)
    assert path.is_file()


def test_write_demographics_coverage(tmp_path):
    df = pd.DataFrame(
        {
            "sex": ["M", "F"],
            "age": [50, None],
            "race": ["WHITE", "UNKNOWN"],
        }
    )
    add_age_bands(df)
    path = tmp_path / "coverage.json"
    report = write_demographics_coverage(df, path)
    assert report["fields"]["sex"]["coverage"] == 1.0
    assert report["fields"]["race"]["n_present"] == 1
    assert "gender_curation" in report["limitations"]
    assert json.loads(path.read_text())["n_rows"] == 2


def test_write_flowchart(tmp_path):
    funnel = pd.DataFrame(
        {
            "stage": ["1. Echo", "2. LVEF", "3. Paired"],
            "step": [0, 1, 2],
            "n_studies": [1000, 500, 200],
            "n_subjects": [800, 400, 150],
            "n_dicom_files": [5000, 2500, 1000],
            "excluded_studies": [0, 500, 300],
            "excluded_dicom_files": [0, 2500, 1500],
        }
    )
    path = tmp_path / "flow.md"
    write_flowchart(funnel, path, "window +/-24h")
    text = path.read_text()
    assert "flowchart TD" in text
    assert "studies = 200" in text


def test_bigquery_dry_run_estimates_without_execution():
    class FakeJob:
        total_bytes_processed = 123456

    class FakeClient:
        def query(self, sql, job_config):
            assert sql == "SELECT 1"
            assert job_config.dry_run is True
            assert job_config.use_query_cache is False
            return FakeJob()

    assert estimate_query_bytes(FakeClient(), "SELECT 1") == 123456


def test_funnel_query_enforces_maximum_bytes_billed():
    result = pd.DataFrame(
        {
            "stage": ["1. Echo"],
            "step": [0],
            "n_studies": [10],
            "n_subjects": [8],
            "n_dicom_files": [20],
        }
    )

    class FakeJob:
        def to_dataframe(self):
            return result.copy()

    class FakeClient:
        def query(self, sql, job_config):
            assert "ORDER BY step" in sql
            assert job_config.maximum_bytes_billed == 1024
            return FakeJob()

    cte = "WITH echo_base AS (SELECT 1 AS subject_id, 1 AS echo_study_id), "
    sql = build_funnel_sql(cte, "window", require_admission=True)
    assert "ECG within window" in sql
    funnel = run_funnel(
        FakeClient(), cte, "window", require_admission=True, maximum_bytes_billed=1024
    )
    assert funnel.loc[0, "excluded_studies"] == 0


def test_summarize_sensitivity_compares_final_rows():
    funnels = {
        "window_24h": pd.DataFrame(
            {
                "stage": ["1. Echo", "2. Paired"],
                "n_studies": [1000, 200],
                "n_subjects": [900, 180],
                "excluded_studies": [0, 800],
            }
        ),
        "window_48h": pd.DataFrame(
            {
                "stage": ["1. Echo", "2. Paired"],
                "n_studies": [1000, 260],
                "n_subjects": [900, 230],
                "excluded_studies": [0, 740],
            }
        ),
    }

    summary = summarize_sensitivity(funnels)

    assert summary.loc[0, "scenario"] == "window_24h"
    assert summary.loc[0, "final_rows"] == 200
    assert summary.loc[1, "gain_vs_first"] == 60
    assert summary.loc[1, "gain_vs_first_pct"] == 30.0
