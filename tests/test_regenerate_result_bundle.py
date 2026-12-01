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


GOOD = "a" * 64


def _bundle(out: Path, manifest_sha256: str = GOOD, skip: tuple[str, ...] = ()) -> None:
    """Write every file the runner regenerates, each naming ``manifest_sha256``."""
    for name in rrb.REGENERATED_JSON:
        if name not in skip:
            (out / name).write_text(
                json.dumps({"provenance": {"manifest_sha256": manifest_sha256}})
            )


def _other_pipelines(out: Path) -> None:
    """Files other PRs put in docs/results/, shaped like the real ones."""
    (out / "cohort_sensitivity.json").write_text(json.dumps({"rows": 1180}))
    # #86: the root hash is input_sha256 and the per-fold hashes name fold parquets.
    (out / "kfold_manifest.json").write_text(
        json.dumps(
            {
                "input_sha256": "c" * 64,
                "folds": [{"fold": i, "manifest_sha256": f"{i}" * 64} for i in range(5)],
            }
        )
    )
    (out / "kfold_results.json").write_text(
        json.dumps({"provenance": {"kfold_manifest_sha256": "d" * 64}})
    )
    # #114: a BigQuery audit with counts only, no manifest hash at all.
    (out / "valve_label_audit.json").write_text(json.dumps({"task": "D10", "counts": {}}))


def test_regenerated_list_matches_what_export_writes():
    source = (REPO / "scripts" / "export_result_bundle.py").read_text()
    for name in rrb.REGENERATED_JSON:
        if name.startswith("calibration_"):
            assert 'f"calibration_{cond}.json"' in source
        else:
            assert f'"{name}"' in source, name


def test_good_run_passes_with_files_from_other_pipelines(tmp_path):
    _bundle(tmp_path)
    _other_pipelines(tmp_path)
    assert rrb.check_bundle_provenance(tmp_path, GOOD) == []
    how = {name: text for name, _, text in rrb.provenance_report(tmp_path, GOOD)}
    for name in ("cohort_sensitivity.json", "kfold_manifest.json", "valve_label_audit.json"):
        assert how[name] == "not regenerated here"
    assert how["baseline_gap.json"] == "names aaaaaaaa…"


def test_regenerated_file_missing_or_on_another_manifest_fails(tmp_path):
    _bundle(tmp_path, skip=("baseline_gap.json",))
    (tmp_path / "fairness_metrics.json").write_text(json.dumps({"manifest_sha256": "b" * 64}))
    assert rrb.check_bundle_provenance(tmp_path, GOOD) == [
        "fairness_metrics.json: does not name manifest aaaaaaaa…",
        "baseline_gap.json: not written by this run",
    ]


def test_legacy_manifest_fails_regenerated_and_other_files(tmp_path):
    _bundle(tmp_path)
    legacy = json.dumps({"manifest_sha256": rrb.LEGACY_MANIFEST_SHA256})
    (tmp_path / "missing_modality.metrics.json").write_text(legacy)
    (tmp_path / "kfold_manifest.json").write_text(
        json.dumps({"input_sha256": rrb.LEGACY_MANIFEST_SHA256})
    )
    assert rrb.check_bundle_provenance(tmp_path, GOOD) == [
        "missing_modality.metrics.json: still names the legacy manifest",
        "kfold_manifest.json: still names the legacy manifest",
    ]


def _trained_probes(probes: Path, manifest_sha256: str = GOOD) -> Path:
    """A probes dir laid out the way train_probes.py --probe all leaves it."""
    checkpoints = {}
    for probe, filename in rrb.CHECKPOINT_FILES.items():
        path = probes / probe / filename
        path.parent.mkdir(parents=True)
        path.write_bytes(probe.encode())
        checkpoints[probe] = sha256_file(path)
    meta = {"manifest_sha256": manifest_sha256, "checkpoint_sha256": checkpoints}
    (probes / "run_metadata.json").write_text(json.dumps(meta))
    return probes


def test_skip_train_accepts_checkpoints_trained_on_this_manifest(tmp_path):
    rrb.check_trained_on(_trained_probes(tmp_path / "probes"), GOOD)


def test_skip_train_refuses_another_manifest(tmp_path):
    probes = _trained_probes(tmp_path / "probes", manifest_sha256=rrb.LEGACY_MANIFEST_SHA256)
    with pytest.raises(SystemExit, match="trained on manifest 81694c9b…, not aaaaaaaa…"):
        rrb.check_trained_on(probes, GOOD)


def test_skip_train_refuses_missing_metadata_or_key(tmp_path):
    probes = tmp_path / "probes"
    probes.mkdir()
    with pytest.raises(SystemExit, match="run_metadata.json not found"):
        rrb.check_trained_on(probes, GOOD)
    (probes / "run_metadata.json").write_text(json.dumps({"seed": 42}))
    with pytest.raises(SystemExit, match="has no manifest_sha256"):
        rrb.check_trained_on(probes, GOOD)


def test_skip_train_refuses_a_checkpoint_replaced_after_training(tmp_path):
    probes = _trained_probes(tmp_path / "probes")
    (probes / "fused" / "cross_attn_fused.pt").write_bytes(b"retrained elsewhere")
    with pytest.raises(SystemExit, match="is not the checkpoint"):
        rrb.check_trained_on(probes, GOOD)


def test_main_runs_the_skip_train_check_before_any_stage(tmp_path, monkeypatch):
    m = _manifest(tmp_path / "m.parquet", 3)
    probes = _trained_probes(tmp_path / "probes", manifest_sha256="b" * 64)
    ran = []
    monkeypatch.setattr(rrb.subprocess, "run", lambda cmd, check: ran.append(cmd))
    args = ["--manifest", str(m), "--expected-rows", "3", "--expected-sha256", ""]
    with pytest.raises(SystemExit, match="Retrain without --skip-train"):
        rrb.main([*args, "--skip-train", "--probes", str(probes)])
    assert ran == []
