"""Label-audit package: sampling, blinding, flag rules, statistics, templates, path guard.

Everything here is synthetic. The manifest fixture is random numbers shaped like the real
one, and the "predictions" are the labels plus noise -- no model, no MIMIC data.
"""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("openpyxl")
pytest.importorskip("torch")

from openpyxl import load_workbook

from primed_ai.annotation import scoring, selection, sheets
from primed_ai.probes.common import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "annotation" / "output"


def _cases(n=200, seed=0):
    rng = np.random.default_rng(seed)
    lvef = rng.uniform(15, 75, n).round(1)
    return pd.DataFrame(
        {
            "subject_id": np.arange(n),
            "study_ref": np.arange(n) + 9000,
            "recorded_lvef": lvef,
            "lvef_measurement": rng.choice(["lvef", "biplane_lvef"], n),
            "prediction": lvef + rng.normal(0, 8, n),
        }
    ).assign(residual=lambda d: d["prediction"] - d["recorded_lvef"])


def _manifest(tmp_path, n=90):
    rng = np.random.default_rng(1)
    lvef = rng.uniform(15, 75, n)
    path = tmp_path / "manifest.parquet"
    pd.DataFrame(
        {
            "subject_id": np.arange(n),
            "echo_study_id": np.arange(n) + 9000,
            "ecg_study_id": np.arange(n) + 5000,
            "lvef": lvef,
            "lvef_measurement": "lvef",
            "lvef_upper": np.where(np.arange(n) % 2 == 0, lvef + 5, np.nan),
            "ef_le_40": lvef <= 40,
            "sex": rng.choice(["F", "M"], n),
            "split": np.array(["train", "val", "test"])[np.arange(n) % 3],
            "echo_embedding": list(rng.standard_normal((n, 8)).astype(np.float32)),
            "ecg_embedding": list(rng.standard_normal((n, 6)).astype(np.float32)),
        }
    ).to_parquet(path, index=False)
    test_lvef = lvef[np.arange(n) % 3 == 2]
    payload = {
        "manifest_sha256": sha256_file(path),
        "predictions": {
            "full": {
                "lvef": test_lvef.round(4).tolist(),
                "prediction": (test_lvef + rng.normal(0, 8, len(test_lvef))).round(4).tolist(),
            }
        },
    }
    preds = tmp_path / "missing_modality.json"
    preds.write_text(json.dumps(payload))
    return path, preds, payload


def test_strata_sizes_and_no_overlap():
    sample, practice, shortfalls = selection.select_cases(_cases(), n_practice=3)
    assert sample["stratum"].value_counts().to_dict() == {
        "near_threshold": 20,
        "large_error": 20,
        "random": 10,
    }
    assert shortfalls == {}
    assert sample["study_ref"].is_unique
    assert sample.loc[sample["stratum"] == "near_threshold", "recorded_lvef"].between(35, 45).all()
    assert list(sample["case_id"]) == [f"A{i:02d}" for i in range(1, 51)]
    assert len(practice) == 3 and not set(practice["study_ref"]) & set(sample["study_ref"])


def test_large_error_stratum_is_the_worst_of_what_is_left():
    cases = _cases()
    sample, _, _ = selection.select_cases(cases)
    near = sample.loc[sample["stratum"] == "near_threshold", "study_ref"]
    rest = cases[~cases["study_ref"].isin(near)]
    worst = rest.loc[rest["residual"].abs().nlargest(20).index, "study_ref"]
    assert set(sample.loc[sample["stratum"] == "large_error", "study_ref"]) == set(worst)


def test_shortfall_goes_to_random_stratum():
    cases = _cases()
    in_window = cases["recorded_lvef"].between(35, 45)
    cases = pd.concat([cases[~in_window], cases[in_window].head(4)])
    sample, _, shortfalls = selection.select_cases(cases)
    assert shortfalls == {"near_threshold": 16}
    assert sample["stratum"].value_counts().to_dict() == {
        "near_threshold": 4,
        "large_error": 20,
        "random": 26,
    }
    assert sample["study_ref"].is_unique


def test_selection_is_deterministic_and_seeded():
    a, _, _ = selection.select_cases(_cases(), seed=42)
    b, _, _ = selection.select_cases(_cases(), seed=42)
    c, _, _ = selection.select_cases(_cases(), seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert list(a["study_ref"]) != list(c["study_ref"])


def test_case_order_does_not_follow_strata():
    sample, _, _ = selection.select_cases(_cases())
    assert sample["stratum"].iloc[:20].nunique() > 1


def test_load_cases_aligns_predictions_to_manifest_rows(tmp_path):
    manifest, preds, payload = _manifest(tmp_path)
    cases = selection.load_cases(manifest, preds)
    assert len(cases) == 30
    assert (cases["study_ref"] % 3 == 2).all()  # test rows only
    np.testing.assert_allclose(cases["prediction"], payload["predictions"]["full"]["prediction"])
    np.testing.assert_allclose(cases["residual"], cases["prediction"] - cases["recorded_lvef"])
    assert "sex" in cases.columns
    # the high end of a reported range rides along when the manifest has it
    assert cases["recorded_lvef_upper"].notna().sum() == 15


def test_load_cases_refuses_predictions_that_do_not_match(tmp_path):
    manifest, preds, payload = _manifest(tmp_path)

    stripped = {k: v for k, v in payload.items() if k != "predictions"}
    preds.write_text(json.dumps(stripped))
    with pytest.raises(SystemExit, match="no 'predictions'"):
        selection.load_cases(manifest, preds)

    preds.write_text(json.dumps({**payload, "manifest_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="scored on manifest"):
        selection.load_cases(manifest, preds)

    shuffled = json.loads(json.dumps(payload))
    shuffled["predictions"]["full"]["lvef"].reverse()
    preds.write_text(json.dumps(shuffled))
    with pytest.raises(SystemExit, match="do not line up"):
        selection.load_cases(manifest, preds)


def test_load_cases_pools_kfold_out_of_fold_predictions(tmp_path):
    n = 60
    rng = np.random.default_rng(2)
    lvef = rng.uniform(15, 75, n)
    base = pd.DataFrame(
        {
            "subject_id": np.arange(n),
            "echo_study_id": np.arange(n) + 9000,
            "ecg_study_id": np.arange(n) + 5000,
            "lvef": lvef,
            "lvef_measurement": "lvef",
            "ef_le_40": lvef <= 40,
            "split": "train",
            "echo_embedding": list(rng.standard_normal((n, 8)).astype(np.float32)),
            "ecg_embedding": list(rng.standard_normal((n, 6)).astype(np.float32)),
        }
    )
    base.to_parquet(tmp_path / "manifest.parquet", index=False)
    folds = []
    for k in range(3):
        fold = base.assign(
            split=np.array(["test", "val", "train"])[(np.arange(n) + 3 - k) % 3],
        )
        path = tmp_path / f"fold_{k}.parquet"
        fold.to_parquet(path, index=False)
        y = fold.loc[fold["split"] == "test", "lvef"].to_numpy()
        result = tmp_path / f"fold_{k}.json"
        result.write_text(
            json.dumps(
                {
                    "manifest_sha256": sha256_file(path),
                    "predictions": {"full": {"lvef": y.tolist(), "prediction": (y + k).tolist()}},
                }
            )
        )
        folds.append(
            {"fold": k, "manifest_path": str(path), "missing_modality_result_path": str(result)}
        )
    kfold = tmp_path / "kfold_results.json"
    kfold.write_text(json.dumps({"n_folds": 3, "provenance": {"folds": folds}}))

    cases = selection.load_cases(tmp_path / "manifest.parquet", kfold)
    assert len(cases) == n and cases["study_ref"].is_unique
    np.testing.assert_allclose(cases["residual"], cases["fold"])


def test_labeling_sheet_is_blinded(tmp_path):
    sample, _, _ = selection.select_cases(_cases())
    path = tmp_path / "labeling_sheet.xlsx"
    sheets.save_workbook(sheets.labeling_workbook(sample), path)

    wb = load_workbook(path)
    header = [c.value for c in wb["cases"][1]]
    assert header == list(sheets.LABELING_COLUMNS)
    assert not set(header) & set(sheets.BLINDED_COLUMNS)
    # nothing but ids on the data rows: no label, prediction or stratum hiding in a cell
    cells = {c.value for row in wb["cases"].iter_rows(min_row=2) for c in row} - {None}
    assert cells == set(sample["case_id"]) | set(sample["study_ref"])
    text = " ".join(str(c.value) for row in wb["instructions"].iter_rows() for c in row)
    assert not any(s in text for s in selection.STRATA)


def test_report_mode_sheet_adds_the_report_columns():
    cols = sheets.labeling_columns("report")
    assert {"recorded_lvef", "label_matches_report", "report_lvef"} <= set(cols)
    assert not {"prediction", "residual", "stratum"} & set(cols)
    with pytest.raises(ValueError):
        sheets.labeling_columns("audio")


@pytest.mark.parametrize(
    "label, band, point, expected",
    [
        (40.0, "30–40", None, []),
        (40.0, "41–49", None, ["gate_crossing"]),  # the band alone decides the gate
        (40.0, "50–59", None, ["gate_crossing", "large_diff"]),
        (41.0, "30–40", None, ["gate_crossing"]),
        (41.0, "41–49", None, []),
        (39.0, "41–49", 40, []),  # a point estimate overrides the band
        (39.0, "41–49", 45, ["gate_crossing"]),
        (40.0, "30–40", 41, ["gate_crossing"]),
        (55.0, "≥60", 65, ["large_diff"]),
        (55.0, "≥60", 64, []),
        (30.0, "50–59", 50, ["gate_crossing", "large_diff"]),
        (60.0, "50-59", None, []),  # ASCII hyphen typed by hand
        # band only: a label more than 5 points outside the band is a large difference
        (25.0, "41–49", None, ["gate_crossing", "large_diff"]),
        (75.0, "50–59", None, ["large_diff"]),
        (38.0, "<30", None, ["large_diff"]),
        (41.0, "≥60", None, ["large_diff"]),
        (55.0, "≥60", None, []),  # ">55%" is labelled 55; a reader saying >=60 agrees
        (45.0, "50–59", None, []),
        (65.0, "50–59", None, ["large_diff"]),
        (64.0, "50–59", None, []),
    ],
)
def test_flag_rules(label, band, point, expected):
    row = {
        "recorded_lvef": label,
        "reader_ef_band": band,
        "reader_ef_point": point,
        "image_quality": "good",
        "confidence": "high",
    }
    assert scoring.flag_reasons(row) == expected


def test_low_confidence_and_nondiagnostic_are_flagged():
    base = {"recorded_lvef": 55.0, "reader_ef_band": "50–59", "reader_ef_point": None}
    flag = ["low_confidence_or_nondiagnostic"]
    assert scoring.flag_reasons({**base, "image_quality": "poor", "confidence": "low"}) == flag
    assert scoring.flag_reasons({**base, "image_quality": "poor", "confidence": "medium"}) == []
    nondiag = {
        **base,
        "reader_ef_band": None,
        "image_quality": "non-diagnostic",
        "confidence": None,
    }
    assert scoring.flag_reasons(nondiag) == flag


def test_label_band_edges():
    assert [scoring.label_band(v) for v in (29.9, 30, 40, 40.5, 49.9, 50, 60)] == [
        "<30",
        "30–40",
        "30–40",
        "41–49",
        "41–49",
        "50–59",
        "≥60",
    ]
    # the reader's band and the label's band agree on the gate, whatever the label
    for v in np.arange(10, 90, 0.5):
        assert (scoring.BAND_RANGES[scoring.label_band(v)][1] <= scoring.GATE) == (
            v <= scoring.GATE
        )
    with pytest.raises(ValueError):
        scoring.clean_band("45ish")


def test_clopper_pearson():
    low, high = scoring.clopper_pearson(0, 50)
    assert low == 0.0
    assert high == pytest.approx(0.0711, abs=5e-5)  # the rule of three says 3/50 = 0.06
    assert scoring.clopper_pearson(0, 20)[1] == pytest.approx(0.1684, abs=5e-5)
    low, high = scoring.clopper_pearson(3, 20)
    assert low == pytest.approx(0.0321, abs=5e-4) and high == pytest.approx(0.3789, abs=5e-4)
    assert scoring.clopper_pearson(20, 20)[1] == 1.0


def _completed(sample):
    """A reader who agrees with the label everywhere except three planted cases."""
    labels = sample[["case_id", "study_ref"]].copy()
    labels["reader_ef_band"] = sample["recorded_lvef"].map(scoring.label_band)
    labels["reader_ef_point"] = None
    labels["image_quality"] = "good"
    labels["confidence"] = "high"
    labels["views_used"] = "A4C, A2C"
    labels["comment"] = None
    labels["reader_initials"] = "XX"
    labels["date"] = "2026-01-01"
    labels.loc[0, "reader_ef_point"] = sample.loc[0, "recorded_lvef"].round() + 20
    labels.loc[0, "reader_ef_band"] = scoring.label_band(labels.loc[0, "reader_ef_point"])
    labels.loc[1, "confidence"] = "low"
    labels.loc[2, ["reader_ef_band", "reader_ef_point"]] = None
    labels.loc[2, "image_quality"] = "non-diagnostic"
    return labels


def test_score_roundtrip_through_the_sheets(tmp_path):
    sample, _, _ = selection.select_cases(_cases())
    sheets.save_workbook(sheets.labeling_workbook(_completed(sample)), tmp_path / "done.xlsx")
    labels = sheets.read_sheet(tmp_path / "done.xlsx", sheets.LABELING_COLUMNS)
    scored = scoring.flag_cases(labels, sample)

    flagged = scoring.adjudication_rows(scored)
    assert list(flagged["case_id"]) == ["A01", "A02", "A03"]
    assert "large_diff" in flagged.loc[0, "flag_reason"]
    assert list(flagged.columns) == list(sheets.ADJUDICATION_COLUMNS)
    assert not {"prediction", "residual", "stratum"} & set(flagged.columns)
    assert flagged["date"].isna().all()  # the reader's date must not prefill the adjudicator's

    flagged["adjudicator_decision"] = ["label_wrong", "label_correct", "indeterminate"]
    flagged["error_type"] = ["transcription", None, None]
    sheets.save_workbook(sheets.adjudication_workbook(flagged), tmp_path / "adj.xlsx")
    adjudication = sheets.read_sheet(tmp_path / "adj.xlsx", sheets.ADJUDICATION_COLUMNS)
    summary = scoring.summarize(scored, adjudication)

    assert summary["n_cases"] == 50 and summary["n_flagged"] == 3
    assert summary["overall"]["n_label_wrong"] == 1
    assert summary["overall"]["n_indeterminate"] == 1
    assert summary["overall"]["error_rate"] == 0.02
    assert sum(s["n"] for s in summary["by_stratum"].values()) == 50
    assert summary["by_label_form"] is None  # this key has no recorded range
    assert sum(s["n_label_wrong"] for s in summary["by_stratum"].values()) == 1
    assert sum(s["n_label_wrong"] for s in summary["by_lvef_measurement"].values()) == 1
    assert summary["error_types"] == {"transcription": 1}
    assert 0.8 < summary["reader_vs_label_band_kappa_linear"] <= 1.0
    # aggregate only: no case or study id may leak into the committed summary
    dumped = json.dumps(summary)
    assert not any(str(ref) in dumped for ref in sample["study_ref"])
    assert not any(case in dumped for case in sample["case_id"])


def test_recorded_range_reaches_the_adjudicator_and_the_summary():
    sample, _, _ = selection.select_cases(_cases())
    # a quarter of the labels are the low end of a reported 5-point range
    sample["recorded_lvef_upper"] = np.where(
        np.arange(len(sample)) % 4 == 0, sample["recorded_lvef"] + 5, np.nan
    )
    scored = scoring.flag_cases(_completed(sample), sample)
    flagged = scoring.adjudication_rows(scored)
    assert flagged.loc[0, "recorded_lvef_upper"] == sample.loc[0, "recorded_lvef"] + 5
    assert "recorded_lvef_upper" not in sheets.labeling_columns("visual")
    assert "recorded_lvef_upper" not in sheets.labeling_columns("report")

    flagged["adjudicator_decision"] = ["label_wrong", "label_correct", "indeterminate"]
    forms = scoring.summarize(scored, flagged)["by_label_form"]
    assert forms["low_end_of_range"] == {"n": 13, "n_label_wrong": 1}
    assert forms["single_value"] == {"n": 37, "n_label_wrong": 0}


def test_scoring_refuses_incomplete_sheets():
    sample, _, _ = selection.select_cases(_cases())
    labels = _completed(sample)
    blank = labels.copy()
    blank.loc[5, "reader_ef_band"] = None
    with pytest.raises(ValueError, match="A06"):
        scoring.flag_cases(blank, sample)
    with pytest.raises(ValueError, match="case ids"):
        scoring.flag_cases(labels.iloc[1:], sample)

    ranged = labels.astype({"reader_ef_point": object})
    ranged.loc[7, "reader_ef_point"] = "20-25"
    with pytest.raises(ValueError, match="A08"):
        scoring.flag_cases(ranged, sample)
    ranged.loc[7, "reader_ef_point"] = 0.55  # "55%" typed into Excel
    with pytest.raises(ValueError, match="A08"):
        scoring.flag_cases(ranged, sample)

    scored = scoring.flag_cases(labels, sample)
    pending = scoring.adjudication_rows(scored)
    with pytest.raises(ValueError, match="without an adjudicator decision"):
        scoring.summarize(scored, pending)

    decided = pending.assign(adjudicator_decision="label_correct")
    with pytest.raises(ValueError, match="repeats"):
        scoring.summarize(scored, pd.concat([decided, decided.head(1)]))
    stray = decided.copy()
    stray.loc[0, "case_id"] = "A40"  # not flagged: a decision for it must not be counted
    with pytest.raises(ValueError, match="not flagged"):
        scoring.summarize(scored, stray)


def test_scoring_refuses_a_key_from_another_draw():
    sample, _, _ = selection.select_cases(_cases(), seed=42)
    other, _, _ = selection.select_cases(_cases(), seed=7)
    assert set(sample["case_id"]) == set(other["case_id"])
    with pytest.raises(ValueError, match="different selection run"):
        scoring.flag_cases(_completed(sample), other)


def test_selection_rejects_negative_sizes():
    with pytest.raises(ValueError):
        selection.select_cases(_cases(), n_error=-1)
    with pytest.raises(ValueError):
        selection.select_cases(_cases(), n_practice=-1)
    with pytest.raises(ValueError):
        selection.select_cases(_cases(), near_low=45, near_high=35)


def test_templates_have_expected_columns_and_validations(tmp_path):
    expected = {
        "labeling": (sheets.labeling_workbook, sheets.LABELING_COLUMNS),
        "adjudication": (sheets.adjudication_workbook, sheets.ADJUDICATION_COLUMNS),
    }
    for name, (build, columns) in expected.items():
        path = tmp_path / f"{name}.xlsx"
        sheets.save_workbook(build(), path)
        wb = load_workbook(path)
        ws = wb["cases"]
        assert [c.value for c in ws[1]] == list(columns)
        assert all(c.value is None for row in ws.iter_rows(min_row=2) for c in row)
        assert ws.freeze_panes == "A2" and ws.protection.sheet
        assert ws["A2"].protection.locked and not ws.cell(2, len(columns)).protection.locked
        assert wb["instructions"].max_row == 11

        rules = {}
        for dv in ws.data_validations.dataValidation:
            col = columns[ws[str(dv.sqref).split(":")[0]].column - 1]
            rules[col] = dv
        dropdowns = {c: v for c, v in sheets.DROPDOWNS.items() if c in columns}
        for col, values in dropdowns.items():
            assert rules[col].type == "list"
            assert rules[col].formula1.strip('"').split(",") == list(values)
        if name == "labeling":
            point = rules["reader_ef_point"]
            assert (point.type, point.formula1, point.formula2) == ("whole", "5", "85")
            assert set(rules) == {*dropdowns, "reader_ef_point"}


def _members(path):
    with zipfile.ZipFile(path) as zf:
        assert {i.date_time for i in zf.infolist()} == {(1980, 1, 1, 0, 0, 0)}
        return {i.filename: zf.read(i) for i in zf.infolist()}


def test_committed_templates_match_the_builder(tmp_path):
    for name, build in (
        ("labeling_sheet_template.xlsx", sheets.labeling_workbook),
        ("adjudication_sheet_template.xlsx", sheets.adjudication_workbook),
    ):
        sheets.save_workbook(build(), tmp_path / name)
        sheets.save_workbook(build(), tmp_path / f"again_{name}")
        assert (tmp_path / name).read_bytes() == (tmp_path / f"again_{name}").read_bytes()
        # members, not raw bytes: the deflate stream is allowed to differ between zlib builds
        committed = ROOT / "annotation" / "templates" / name
        assert _members(committed) == _members(tmp_path / name), (
            "rerun scripts/annotation/build_templates.py and commit the result"
        )


def test_output_guard(tmp_path, caplog):
    with pytest.raises(SystemExit, match="refusing to write"):
        sheets.resolve_out_dir(tmp_path / "sheets", OUTPUT_DIR)
    assert not (tmp_path / "sheets").exists()

    # outside any repository: allowed when forced, nothing to warn about
    assert sheets.resolve_out_dir(tmp_path / "sheets", OUTPUT_DIR, force=True).is_dir()
    assert "NOT ignored" not in caplog.text

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitignore").write_text("ignored/\n")
    sheets.resolve_out_dir(repo / "ignored", OUTPUT_DIR, force=True)
    assert "NOT ignored" not in caplog.text
    sheets.resolve_out_dir(repo / "tracked", OUTPUT_DIR, force=True)
    assert "NOT ignored" in caplog.text


def test_default_output_dir_is_gitignored():
    rc = subprocess.run(
        ["git", "check-ignore", "-q", str(OUTPUT_DIR / "labeling_sheet.xlsx")],
        cwd=ROOT,
    ).returncode
    assert rc == 0
