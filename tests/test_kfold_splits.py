import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from make_kfold_splits import (
    find_low_validation_positives,
    main,
    make_subject_folds,
    normalize_binary_target,
    verify_no_subject_overlap,
    verify_test_fold_coverage,
)
from make_splits import file_sha256


def test_five_fold_sizes_match_70_10_20():
    subjects = list(range(100))

    folds = make_subject_folds(
        subjects,
        n_folds=5,
        val_frac=0.10,
        seed=42,
    )

    assert len(folds) == 5

    for fold in folds:
        assert len(fold["train"]) == 70
        assert len(fold["val"]) == 10
        assert len(fold["test"]) == 20


def test_no_subject_leakage_within_folds():
    subjects = list(range(100))

    folds = make_subject_folds(
        subjects,
        n_folds=5,
        val_frac=0.10,
        seed=42,
    )

    for fold in folds:
        verify_no_subject_overlap(fold)


def test_every_subject_is_tested_once():
    subjects = list(range(100))

    folds = make_subject_folds(
        subjects,
        n_folds=5,
        val_frac=0.10,
        seed=42,
    )

    verify_test_fold_coverage(subjects, folds)

    test_subjects = [subject for fold in folds for subject in fold["test"]]

    assert len(test_subjects) == 100
    assert len(set(test_subjects)) == 100


def test_same_seed_is_reproducible():
    subjects = list(range(100))

    folds_a = make_subject_folds(
        subjects,
        n_folds=5,
        val_frac=0.10,
        seed=42,
    )

    folds_b = make_subject_folds(
        subjects,
        n_folds=5,
        val_frac=0.10,
        seed=42,
    )

    assert folds_a == folds_b


def test_different_seed_changes_assignment():
    subjects = list(range(100))

    folds_a = make_subject_folds(
        subjects,
        n_folds=5,
        val_frac=0.10,
        seed=42,
    )

    folds_b = make_subject_folds(
        subjects,
        n_folds=5,
        val_frac=0.10,
        seed=43,
    )

    assert folds_a != folds_b


def test_val_frac_cannot_empty_training_split():
    subjects = list(range(100))

    with pytest.raises(ValueError, match="training split would be empty"):
        make_subject_folds(
            subjects,
            n_folds=2,
            val_frac=0.5,
            seed=42,
        )


def test_main_writes_ef40_counts_and_preserves_canonical_split(
    tmp_path,
    monkeypatch,
):
    input_path = tmp_path / "cohort.parquet"
    out_dir = tmp_path / "kfold"

    cohort = pd.DataFrame(
        {
            "subject_id": list(range(100)),
            "split": ["train"] * 70 + ["val"] * 10 + ["test"] * 20,
            "ef_le_40": [i % 4 == 0 for i in range(100)],
        }
    )
    cohort.to_parquet(input_path, index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_kfold_splits.py",
            "--input",
            str(input_path),
            "--out-dir",
            str(out_dir),
            "--n-folds",
            "5",
            "--val-frac",
            "0.10",
            "--seed",
            "42",
            "--publish-metadata",
            str(tmp_path / "published" / "kfold_manifest.json"),
        ],
    )

    main()

    metadata = json.loads((out_dir / "kfold_manifest.json").read_text(encoding="utf-8"))
    published_metadata = json.loads(
        (tmp_path / "published" / "kfold_manifest.json").read_text(encoding="utf-8")
    )
    assert published_metadata == metadata

    fold_df = pd.read_parquet(out_dir / "fold_0.parquet")
    fold_metadata = metadata["folds"][0]
    assert fold_metadata["manifest_sha256"] == file_sha256(out_dir / "fold_0.parquet")

    assert "split_canonical" in fold_df.columns

    expected_canonical = cohort.sort_values("subject_id")["split"].tolist()
    actual_canonical = fold_df.sort_values("subject_id")["split_canonical"].tolist()
    assert actual_canonical == expected_canonical

    for split in ("train", "val", "test"):
        expected_count = int(
            fold_df.loc[
                fold_df["split"] == split,
                "ef_le_40",
            ].sum()
        )
        assert fold_metadata["ef_le_40_counts"][split] == expected_count


def _valve_cohort() -> pd.DataFrame:
    n = 200
    as_labels = [np.nan if i % 5 == 0 else float(i % 3 == 0) for i in range(n)]
    return pd.DataFrame(
        {
            "subject_id": [i // 2 for i in range(n)],
            "split": (["train"] * 140 + ["val"] * 20 + ["test"] * 40),
            "ef_le_40": [i % 4 == 0 for i in range(n)],
            "as_mod_sev": as_labels,
            "mr_mod_sev": pd.array(
                [None if i % 7 == 0 else i % 2 == 0 for i in range(n)], dtype="boolean"
            ),
        }
    )


def _run_main(monkeypatch, *extra):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_kfold_splits.py",
            "--input",
            "cohort.parquet",
            "--out-dir",
            "kfold",
            "--n-folds",
            "5",
            *extra,
        ],
    )
    main()
    return json.loads(Path("kfold/kfold_manifest.json").read_text(encoding="utf-8"))


def test_normalize_binary_target_keeps_missing_as_unlabelled():
    numeric = normalize_binary_target(pd.Series([1.0, 0.0, np.nan]), "t")
    assert numeric.tolist()[:2] == [True, False]
    assert pd.isna(numeric.iloc[2])

    strings = normalize_binary_target(pd.Series(["Yes", "no", "", None]), "t")
    assert strings.tolist()[:2] == [True, False]
    assert strings.isna().tolist() == [False, False, True, True]

    with pytest.raises(ValueError, match="Could not parse t values"):
        normalize_binary_target(pd.Series([0, 1, 2]), "t")
    with pytest.raises(ValueError, match="Could not parse t value"):
        normalize_binary_target(pd.Series(["maybe"]), "t")


def test_binary_targets_counts_exclude_unlabelled_rows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cohort = _valve_cohort()
    cohort.to_parquet("cohort.parquet", index=False)

    metadata = _run_main(
        monkeypatch, "--binary-targets", "ef_le_40", "as_mod_sev", "mr_mod_sev", "as_mod_sev"
    )

    assert metadata["binary_targets"] == ["ef_le_40", "as_mod_sev", "mr_mod_sev"]
    assert metadata["binary_target_missing_policy"] == "unlabelled_excluded"
    for entry in metadata["folds"]:
        fold_df = pd.read_parquet(f"kfold/fold_{entry['fold']}.parquet")
        counts = entry["binary_target_counts"]
        for split in ("train", "val", "test"):
            in_split = fold_df.loc[fold_df["split"] == split]
            for target in ("as_mod_sev", "mr_mod_sev"):
                labelled = in_split[target].dropna().astype(bool)
                row = counts[target][split]
                assert row["n_labelled"] == len(labelled)
                assert row["n_positive"] == int(labelled.sum())
                assert row["n_negative"] == int((~labelled).sum())
                assert row["n_unlabelled"] == int(in_split[target].isna().sum())
            # The E13 key is still written and agrees with the generic counts.
            assert (
                entry["ef_le_40_counts"][split]
                == counts["ef_le_40"][split]["n_positive"]
                == int(in_split["ef_le_40"].sum())
            )


def test_binary_targets_do_not_change_the_split(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _valve_cohort().to_parquet("cohort.parquet", index=False)

    default = _run_main(monkeypatch)
    flagged = _run_main(monkeypatch, "--binary-targets", "ef_le_40", "as_mod_sev")

    # Without the flag the metadata keeps exactly the E13 schema.
    assert "binary_targets" not in default
    assert all("binary_target_counts" not in entry for entry in default["folds"])

    # With it, removing the added keys gives back the default metadata, so the
    # split, hashes and fold manifests are unchanged.
    flagged.pop("binary_targets")
    flagged.pop("binary_target_missing_policy")
    for entry in flagged["folds"]:
        entry.pop("binary_target_counts")
    assert flagged == default


def test_binary_targets_without_ef40_column(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _valve_cohort().drop(columns=["ef_le_40"]).to_parquet("cohort.parquet", index=False)

    metadata = _run_main(monkeypatch, "--binary-targets", "as_mod_sev")

    assert all("ef_le_40_counts" not in entry for entry in metadata["folds"])
    assert all(set(entry["binary_target_counts"]) == {"as_mod_sev"} for entry in metadata["folds"])


def test_binary_targets_rejects_missing_column(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _valve_cohort().to_parquet("cohort.parquet", index=False)

    with pytest.raises(KeyError, match="tr_mod_sev"):
        _run_main(monkeypatch, "--binary-targets", "tr_mod_sev")
    assert not Path("kfold").exists()


def test_min_val_positives_refuses_per_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _valve_cohort().to_parquet("cohort.parquet", index=False)

    with pytest.raises(ValueError, match=r"as_mod_sev \(fold 0: \d+") as excinfo:
        _run_main(
            monkeypatch,
            "--binary-targets",
            "ef_le_40",
            "as_mod_sev",
            "--min-val-positives",
            "1000",
        )
    assert "ef_le_40 (fold 0:" in str(excinfo.value)
    assert not Path("kfold/kfold_manifest.json").exists()

    metadata = _run_main(monkeypatch, "--binary-targets", "as_mod_sev", "--min-val-positives", "1")
    assert metadata["min_val_positives"] == 1


def test_find_low_validation_positives_reads_legacy_ef40_counts():
    folds = [
        {"fold": 1, "ef_le_40_counts": {"val": 12}},
        {"fold": 0, "ef_le_40_counts": {"val": 3}},
    ]

    assert find_low_validation_positives(folds, ["ef_le_40"], min_val_positives=10) == [
        ("ef_le_40", 0, 3)
    ]
    with pytest.raises(KeyError, match="as_mod_sev"):
        find_low_validation_positives(folds, ["as_mod_sev"], min_val_positives=10)
