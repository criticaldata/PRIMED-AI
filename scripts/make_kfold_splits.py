"""Create reproducible patient-level k-fold splits for the paired LVEF cohort.

E13 requirements:
- Split by unique subject_id, never by study/record.
- Each subject belongs to exactly one outer test fold.
- Within each fold, assign every row to train/val/test.
- Verify zero subject overlap within every fold.
- Preserve approximately the canonical 70/10/20 train/val/test proportions.

E18 extension:
- ``--binary-targets`` reports per-fold, per-split label counts for any list of
  binary columns (e.g. AS / MR / TR gates). A missing value in a target column
  means the row is unlabelled for that target: it is counted in neither the
  positives nor the negatives. Splitting is unchanged and stays patient-level.
- ``--min-val-positives`` refuses to write fold metadata when any target has too
  few validation positives in any fold.
- Without ``--binary-targets`` the metadata is exactly the E13 format
  (``ef_le_40_counts`` only), so existing fold certificates stay reproducible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from check_ef40_prevalence import normalize_ef_le_40
from make_splits import (
    file_sha256,
    hash_values,
    read_cohort,
    verify_no_subject_overlap,
    write_cohort,
)

SPLITS = ("train", "val", "test")
LEGACY_TARGET = "ef_le_40"

_TRUE_STRINGS = {"true", "1", "1.0", "yes", "y"}
_FALSE_STRINGS = {"false", "0", "0.0", "no", "n"}


def normalize_binary_target(series: pd.Series, name: str) -> pd.Series:
    """Convert a binary target to pandas ``boolean`` dtype, keeping missing as <NA>.

    Unlike ``normalize_ef_le_40``, a missing value is *unlabelled*, never negative.
    Values other than 0/1/True/False (or their common string forms) are rejected.
    """
    if series.dtype == bool:
        return series.astype("boolean")

    if str(series.dtype) == "boolean":
        return series

    if pd.api.types.is_numeric_dtype(series):
        observed = set(series.dropna().unique().tolist())
        bad = sorted(observed - {0, 1})
        if bad:
            raise ValueError(f"Could not parse {name} values: {bad}")
        return series.map(lambda value: pd.NA if pd.isna(value) else bool(value)).astype("boolean")

    def parse(value: Any) -> Any:
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            return pd.NA
        text = str(value).strip().lower()
        if text in ("", "nan", "none", "<na>"):
            return pd.NA
        if text in _TRUE_STRINGS:
            return True
        if text in _FALSE_STRINGS:
            return False
        raise ValueError(f"Could not parse {name} value: {value!r}")

    return series.map(parse).astype("boolean")


def binary_target_counts(
    labels: pd.Series,
    splits: pd.Series,
) -> dict[str, dict[str, int]]:
    """Count labelled, positive and negative rows per split for one target."""
    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        in_split = labels[splits == split]
        labelled = in_split.dropna()
        n_positive = int(labelled.sum())
        counts[split] = {
            "n_labelled": int(len(labelled)),
            "n_positive": n_positive,
            "n_negative": int(len(labelled)) - n_positive,
            "n_unlabelled": int(len(in_split)) - int(len(labelled)),
        }
    return counts


def validation_positive_count(fold_metadata: dict[str, Any], target: str) -> int:
    """Read one fold's validation positives for ``target`` from fold metadata.

    Reads ``binary_target_counts`` when present and falls back to the E13
    ``ef_le_40_counts`` entry for the EF<=40 gate, so older certificates still load.
    """
    per_target = fold_metadata.get("binary_target_counts")
    if isinstance(per_target, dict) and target in per_target:
        return int(per_target[target]["val"]["n_positive"])
    if target == LEGACY_TARGET and "ef_le_40_counts" in fold_metadata:
        return int(fold_metadata["ef_le_40_counts"]["val"])
    raise KeyError(
        f"Fold {fold_metadata.get('fold')} metadata has no validation counts for {target!r}. "
        "Regenerate folds with make_kfold_splits.py --binary-targets."
    )


def find_low_validation_positives(
    fold_metadata: list[dict[str, Any]],
    targets: list[str] | tuple[str, ...],
    *,
    min_val_positives: int,
) -> list[tuple[str, int, int]]:
    """Return ``(target, fold, count)`` for every fold below the validation-positive floor."""
    if min_val_positives < 1:
        raise ValueError("min_val_positives must be at least 1.")
    low = []
    for target in targets:
        for entry in sorted(fold_metadata, key=lambda row: int(row["fold"])):
            count = validation_positive_count(entry, target)
            if count < min_val_positives:
                low.append((target, int(entry["fold"]), count))
    return low


def format_low_validation_positives(
    low: list[tuple[str, int, int]],
    *,
    min_val_positives: int,
) -> str:
    """Describe low validation-positive folds, grouped by target."""
    by_target: dict[str, list[str]] = {}
    for target, fold, count in low:
        by_target.setdefault(target, []).append(f"fold {fold}: {count}")
    details = "; ".join(f"{target} ({', '.join(rows)})" for target, rows in by_target.items())
    return (
        f"Validation positive counts are below the requested minimum ({min_val_positives}) "
        f"for: {details}. Checkpoint selection may be unstable."
    )


def make_subject_folds(
    subjects: list[Any],
    *,
    n_folds: int = 5,
    val_frac: float = 0.10,
    seed: int = 42,
) -> list[dict[str, list[Any]]]:
    """Create patient-level outer folds with an inner validation holdout."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")

    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be between 0 and 1.")

    if val_frac >= 1.0 - (1.0 / n_folds):
        raise ValueError(
            "val_frac is too large for the requested number of folds; "
            "the training split would be empty."
        )
    subjects = sorted(subjects, key=lambda x: str(x))

    if len(subjects) < n_folds:
        raise ValueError(
            f"Need at least {n_folds} subjects for {n_folds}-fold CV; got {len(subjects)}."
        )

    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(subjects))

    test_folds = [list(x) for x in np.array_split(shuffled, n_folds)]
    folds: list[dict[str, list[Any]]] = []

    for fold_idx, test_subjects in enumerate(test_folds):
        test_set = set(test_subjects)
        remaining = [s for s in shuffled if s not in test_set]

        # val_frac is expressed relative to the full cohort.
        # With 5 folds, test is ~20%; selecting 10% of the full cohort
        # for validation leaves approximately 70% for training.
        n_val = max(1, int(round(len(subjects) * val_frac)))

        fold_rng = np.random.default_rng(seed + fold_idx + 1)
        remaining_shuffled = list(fold_rng.permutation(remaining))

        val_subjects = remaining_shuffled[:n_val]
        train_subjects = remaining_shuffled[n_val:]

        split = {
            "train": train_subjects,
            "val": val_subjects,
            "test": test_subjects,
        }
        verify_no_subject_overlap(split)
        folds.append(split)

    return folds


def verify_test_fold_coverage(
    subjects: list[Any],
    folds: list[dict[str, list[Any]]],
) -> None:
    """Verify that every subject appears in exactly one outer test fold."""
    test_subjects = [subject for fold in folds for subject in fold["test"]]

    if len(test_subjects) != len(set(test_subjects)):
        raise AssertionError("A subject appears in more than one outer test fold.")

    if set(test_subjects) != set(subjects):
        raise AssertionError("Outer test folds do not cover every subject exactly once.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/echo_hubert_manifest.parquet"),
        help="Joined EchoJEPA + HuBERT manifest.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/kfold"),
        help="Directory where fold-specific manifests and metadata are written.",
    )
    parser.add_argument(
        "--publish-metadata",
        type=Path,
        help="Optional aggregate-only copy of kfold_manifest.json for docs/results.",
    )
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--binary-targets",
        nargs="+",
        metavar="COLUMN",
        help=(
            "Binary target columns to count per fold and split (e.g. ef_le_40 as_mod_sev "
            "mr_mod_sev). Missing values are unlabelled, not negative. Without this flag "
            "only the E13 ef_le_40 counts are written."
        ),
    )
    parser.add_argument(
        "--min-val-positives",
        type=int,
        help=(
            "Refuse to write fold metadata when any binary target has fewer validation "
            "positives than this in any fold. Off by default."
        ),
    )
    args = parser.parse_args()

    cohort = read_cohort(args.input)

    if "subject_id" not in cohort.columns:
        raise KeyError("Input cohort must contain a subject_id column.")

    if cohort["subject_id"].isna().any():
        raise ValueError("Input cohort contains missing subject_id values.")

    binary_targets: list[str] | None = None
    if args.binary_targets:
        binary_targets = list(dict.fromkeys(args.binary_targets))
        missing = [target for target in binary_targets if target not in cohort.columns]
        if missing:
            raise KeyError(f"Input cohort is missing binary target columns: {missing}")
        # Parse once up front so a bad encoding fails before any fold is written.
        target_labels = {
            target: normalize_binary_target(cohort[target], target) for target in binary_targets
        }
    if args.min_val_positives is not None and args.min_val_positives < 1:
        parser.error("--min-val-positives must be at least 1.")

    subjects = cohort["subject_id"].drop_duplicates().tolist()

    folds = make_subject_folds(
        subjects,
        n_folds=args.n_folds,
        val_frac=args.val_frac,
        seed=args.seed,
    )

    verify_test_fold_coverage(subjects, folds)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fold_metadata = []

    for fold_idx, splits in enumerate(folds):
        verify_no_subject_overlap(splits)

        split_lookup = {
            subject_id: split for split, subject_ids in splits.items() for subject_id in subject_ids
        }

        fold_df = cohort.copy()

        if "split" in fold_df.columns:
            fold_df["split_canonical"] = fold_df["split"]

        fold_df["split"] = fold_df["subject_id"].map(split_lookup)

        if fold_df["split"].isna().any():
            raise AssertionError(f"Fold {fold_idx}: some cohort rows were not assigned a split.")

        output_splits = {
            split: (fold_df.loc[fold_df["split"] == split, "subject_id"].drop_duplicates().tolist())
            for split in ("train", "val", "test")
        }
        verify_no_subject_overlap(output_splits)

        fold_path = args.out_dir / f"fold_{fold_idx}.parquet"
        write_cohort(fold_df, fold_path)

        subject_split_df = pd.DataFrame(
            [
                {
                    "subject_id": subject_id,
                    "split": split,
                }
                for split, subject_ids in splits.items()
                for subject_id in subject_ids
            ]
        ).sort_values(["split", "subject_id"])

        subject_split_path = args.out_dir / f"fold_{fold_idx}_subjects.csv"
        subject_split_df.to_csv(subject_split_path, index=False)

        row_counts = {
            split: int((fold_df["split"] == split).sum()) for split in ("train", "val", "test")
        }

        subject_counts = {
            split: int(fold_df.loc[fold_df["split"] == split, "subject_id"].nunique())
            for split in ("train", "val", "test")
        }

        entry: dict[str, Any] = {
            "fold": fold_idx,
            "manifest_path": str(fold_path),
            "manifest_sha256": file_sha256(fold_path),
            "subject_splits_path": str(subject_split_path),
            "row_counts": row_counts,
            "subject_counts": subject_counts,
        }

        # E13 format: EF<=40 positives per split, exactly as before when no
        # --binary-targets are given. With --binary-targets it is still written when
        # ef_le_40 is one of them, so older readers of ef_le_40_counts keep working.
        if binary_targets is None:
            ef40_bool = normalize_ef_le_40(fold_df[LEGACY_TARGET])
            entry["ef_le_40_counts"] = {
                split: int(ef40_bool.loc[fold_df["split"] == split].sum())
                for split in ("train", "val", "test")
            }
        elif LEGACY_TARGET in binary_targets:
            ef40_labels = target_labels[LEGACY_TARGET]
            entry["ef_le_40_counts"] = {
                split: int(ef40_labels.loc[fold_df["split"] == split].dropna().sum())
                for split in ("train", "val", "test")
            }

        if binary_targets is not None:
            entry["binary_target_counts"] = {
                target: binary_target_counts(target_labels[target], fold_df["split"])
                for target in binary_targets
            }

        entry["split_subject_id_hashes"] = {
            split: hash_values(subject_ids) for split, subject_ids in splits.items()
        }
        entry["leakage_check"] = {
            "train_val_overlap": 0,
            "train_test_overlap": 0,
            "val_test_overlap": 0,
        }
        fold_metadata.append(entry)

        print(f"Fold {fold_idx}: rows={row_counts}, subjects={subject_counts}")
        if binary_targets is not None:
            for target, counts in entry["binary_target_counts"].items():
                summary = ", ".join(
                    f"{split} {counts[split]['n_positive']}/{counts[split]['n_labelled']}"
                    for split in SPLITS
                )
                print(f"  {target} positives/labelled: {summary}")

    if args.min_val_positives is not None:
        checked_targets = binary_targets or [LEGACY_TARGET]
        low = find_low_validation_positives(
            fold_metadata,
            checked_targets,
            min_val_positives=args.min_val_positives,
        )
        if low:
            raise ValueError(
                format_low_validation_positives(low, min_val_positives=args.min_val_positives)
                + " Fold metadata was not written."
            )

    metadata = {
        "task": "E13_patient_level_kfold",
        "input_path": str(args.input),
        "input_sha256": file_sha256(args.input),
        "seed": args.seed,
        "n_folds": args.n_folds,
        "val_frac": args.val_frac,
        "n_rows": int(len(cohort)),
        "n_subjects": int(len(subjects)),
        "subject_id_hash": hash_values(subjects),
        "outer_test_coverage": {
            "n_unique_test_subjects": int(
                len({subject for fold in folds for subject in fold["test"]})
            ),
            "expected_subjects": int(len(subjects)),
            "each_subject_tested_once": True,
        },
        "folds": fold_metadata,
    }
    if binary_targets is not None:
        # Appended last so the E13 key order is untouched.
        metadata["binary_targets"] = binary_targets
        metadata["binary_target_missing_policy"] = "unlabelled_excluded"
    if args.min_val_positives is not None:
        metadata["min_val_positives"] = args.min_val_positives

    metadata_text = json.dumps(metadata, indent=2) + "\n"
    metadata_path = args.out_dir / "kfold_manifest.json"
    metadata_path.write_text(metadata_text, encoding="utf-8")
    if args.publish_metadata:
        args.publish_metadata.parent.mkdir(parents=True, exist_ok=True)
        args.publish_metadata.write_text(metadata_text, encoding="utf-8")

    print(f"Wrote {args.n_folds} fold manifests to: {args.out_dir}")
    print(f"Wrote k-fold metadata to: {metadata_path}")
    if args.publish_metadata:
        print(f"Published aggregate metadata to: {args.publish_metadata}")
    print("Leakage check passed for every fold.")
    print("Every subject appears in exactly one outer test fold.")


if __name__ == "__main__":
    main()
