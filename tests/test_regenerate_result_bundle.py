"""Tests for the E14b (#111) result-bundle regeneration runner."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import regenerate_result_bundle as rrb

from primed_ai.probes.common import sha256_file

REPO = Path(__file__).resolve().parents[1]


def _manifest(path: Path, rows: int) -> Path:
    pd.DataFrame({"subject_id": range(rows), "lvef": [55.0] * rows}).to_parquet(path)
    return path


def test_guard_accepts_expected_rows_without_hash(tmp_path):
    m = _manifest(tmp_path / "m.parquet", 7)
    assert rrb.check_manifest(m, expected_rows=7, expected_sha256=None) == sha256_file(m)


def test_guard_rejects_wrong_row_count_and_names_legacy(tmp_path):
    m = _manifest(tmp_path / "m.parquet", rrb.LEGACY_MANIFEST_ROWS)
    with pytest.raises(SystemExit, match="legacy pre-#75 row count"):
        rrb.check_manifest(m, expected_sha256=None)


def test_guard_rejects_legacy_hash_before_anything_else(tmp_path, monkeypatch):
    m = _manifest(tmp_path / "m.parquet", 3)
    monkeypatch.setattr(rrb, "LEGACY_MANIFEST_SHA256", sha256_file(m))
    with pytest.raises(SystemExit, match="legacy pre-#75"):
        rrb.check_manifest(m, expected_rows=3, expected_sha256=None)


def test_guard_rejects_hash_mismatch_and_missing_file(tmp_path):
    m = _manifest(tmp_path / "m.parquet", 3)
    with pytest.raises(SystemExit, match="expected cfb7664f"):
        rrb.check_manifest(m, expected_rows=3)
    with pytest.raises(SystemExit, match="not found"):
        rrb.check_manifest(tmp_path / "absent.parquet")


def test_every_flag_exists_in_the_called_script():
    """Commands are built against the scripts' real argparse, not a guess at it."""
    cmds = rrb.build_commands(rrb.parse_args([]))
    scripts = [cmd[1] for cmd in cmds]
    assert scripts[0] == "scripts/train_probes.py"
    assert scripts[-1] == "scripts/export_result_bundle.py"
    for cmd in cmds:
        source = (REPO / cmd[1]).read_text()
        declared = set(re.findall(r'"(--[a-z0-9-]+)"', source))
        for token in cmd[2:]:
            if token.startswith("--"):
                assert token in declared, f"{cmd[1]} has no {token}"


def test_pipeline_order_and_skip_train():
    names = [Path(c[1]).stem for c in rrb.build_commands(rrb.parse_args([]))]
    assert names == [
        "train_probes",
        "evaluate_missing_modality",
        "evaluate_fairness",
        "evaluate_calibration",
        "evaluate_calibration",
        "evaluate_calibration",
        "diagnose_baseline_gap",
        "run_failure_analysis",
        "run_failure_analysis",
        "export_result_bundle",
    ]
    skipped = rrb.build_commands(rrb.parse_args(["--skip-train"]))
    assert "scripts/train_probes.py" not in [c[1] for c in skipped]


def test_dry_run_prints_without_touching_the_manifest(capsys):
    assert rrb.main(["--dry-run", "--manifest", "does/not/exist.parquet"]) == 0
    assert capsys.readouterr().out.count("scripts/") == 10


def test_verify_sums_reports_missing_and_mismatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("a.json").write_text("{}")
    Path("b.json").write_text("{}")
    Path("SHA256SUMS").write_text(
        f"{sha256_file('a.json')}  a.json\n{'0' * 64}  b.json\n{'0' * 64}  gone.json\n"
    )
    assert rrb.verify_sums(Path("SHA256SUMS")) == [
        "b.json: checksum mismatch",
        "gone.json: missing",
    ]


def test_bundle_provenance_check(tmp_path):
    good = "a" * 64
    (tmp_path / "ok.json").write_text(json.dumps({"provenance": {"manifest_sha256": good}}))
    (tmp_path / "kfold.json").write_text(json.dumps({"input_sha256": good}))
    (tmp_path / "old.json").write_text(json.dumps({"manifest_sha256": rrb.LEGACY_MANIFEST_SHA256}))
    (tmp_path / "other.json").write_text(json.dumps({"manifest_sha256": "b" * 64}))
    (tmp_path / "cohort_sensitivity.json").write_text(json.dumps({"rows": 1180}))
    assert rrb.check_bundle_provenance(tmp_path, good) == [
        "old.json: still names the legacy manifest",
        "other.json: does not name manifest aaaaaaaa…",
    ]


ROOT = "c" * 64


def _kfold_files(out: Path, *, input_sha256: str = ROOT, pointer: str | None = None) -> None:
    """Fixtures shaped like the #86 docs/results/kfold_*.json files."""
    folds = [
        {
            "fold": i,
            "manifest_path": f"data/processed/kfold/fold_{i}.parquet",
            "manifest_sha256": f"{i}" * 64,
        }
        for i in range(5)
    ]
    kfold_manifest = out / "kfold_manifest.json"
    kfold_manifest.write_text(
        json.dumps(
            {"task": "E13_patient_level_kfold", "input_sha256": input_sha256, "folds": folds}
        )
    )
    (out / "kfold_results.json").write_text(
        json.dumps(
            {
                "n_folds": 5,
                "provenance": {
                    "kfold_manifest_path": "docs/results/kfold_manifest.json",
                    "kfold_manifest_sha256": pointer or sha256_file(kfold_manifest),
                    "folds": folds,
                },
            }
        )
    )


def test_per_fold_hashes_alone_never_name_the_root(tmp_path):
    _kfold_files(tmp_path)
    results = json.loads((tmp_path / "kfold_results.json").read_text())
    assert ROOT not in rrb._hash_values(results)


def test_kfold_files_trace_to_the_root_manifest(tmp_path):
    _kfold_files(tmp_path)
    (tmp_path / "cohort_sensitivity.json").write_text(json.dumps({"rows": 1180}))
    assert rrb.check_bundle_provenance(tmp_path, ROOT) == []
    how = {name: text for name, _, text in rrb.provenance_report(tmp_path, ROOT)}
    assert how["kfold_manifest.json"].startswith("traced: input_sha256")
    assert how["kfold_results.json"] == "traced: via kfold_manifest.json to cccccccc…"
    assert how["cohort_sensitivity.json"].startswith("exempt: BigQuery")


def test_kfold_manifest_from_another_root_fails_both_files(tmp_path):
    _kfold_files(tmp_path, input_sha256="d" * 64)
    assert rrb.check_bundle_provenance(tmp_path, ROOT) == [
        "kfold_manifest.json: input_sha256 is dddddddd…, not manifest cccccccc…",
        "kfold_results.json: traced to kfold_manifest.json, which does not trace to the manifest",
    ]


def test_kfold_results_pointer_must_match_the_sibling_file(tmp_path):
    _kfold_files(tmp_path, pointer="e" * 64)
    assert rrb.check_bundle_provenance(tmp_path, ROOT) == [
        "kfold_results.json: provenance.kfold_manifest_sha256 does not match kfold_manifest.json"
    ]


def test_kfold_results_without_its_manifest_cannot_be_traced(tmp_path):
    _kfold_files(tmp_path)
    (tmp_path / "kfold_manifest.json").unlink()
    assert rrb.check_bundle_provenance(tmp_path, ROOT) == [
        f"kfold_results.json: cannot trace: kfold_manifest.json is not in {tmp_path}"
    ]


def test_kfold_file_naming_the_legacy_manifest_still_fails(tmp_path):
    _kfold_files(tmp_path, input_sha256=rrb.LEGACY_MANIFEST_SHA256)
    problems = rrb.check_bundle_provenance(tmp_path, ROOT)
    assert problems[0] == "kfold_manifest.json: still names the legacy manifest"
