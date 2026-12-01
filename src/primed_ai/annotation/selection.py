"""Pick the label-audit cases: near the EF<=40 gate, large model error, random control."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from primed_ai.probes.common import sha256_file

log = logging.getLogger(__name__)

STRATA = ("near_threshold", "large_error", "random")
PREDICTION_BLOCKS = {"test": "predictions", "val": "predictions_val"}
KEY_COLUMNS = ("subject_id", "echo_study_id", "lvef", "lvef_measurement")
# lvef_upper is the high end of a reported range ("40-45%" is labelled 40). The cohort
# builder does not write it to the manifest today; the key carries it when it is there.
OPTIONAL_COLUMNS = ("lvef_upper", "sex", "age", "race")


def _align(manifest_path: Path, payload: dict, split: str, source: str) -> pd.DataFrame:
    """Attach one result JSON's ``full`` predictions to the manifest rows they were scored on.

    The dump has no row ids -- it is three parallel lists in loader order -- so the rows
    are rebuilt the way the eval built them and checked against the dumped labels.
    """
    # deferred: pulls in torch, which the template and scoring paths have no use for
    from primed_ai.probes.cross_attn import prepare_fused_probe_data

    if split not in PREDICTION_BLOCKS:
        raise SystemExit(
            f"no held-out predictions are written for split {split!r}; use test or val"
        )
    block = payload.get(PREDICTION_BLOCKS[split], {}).get("full")
    if block is None:
        raise SystemExit(
            f"{source} has no '{PREDICTION_BLOCKS[split]}' -> 'full' block. Point --predictions "
            "at the raw results/missing_modality.json; the docs/results copy has the "
            "per-example predictions stripped."
        )
    absent = [k for k in ("lvef", "prediction") if k not in block]
    if absent:
        raise SystemExit(f"{source}: the 'full' predictions block is missing {absent}")

    recorded = payload.get("manifest_sha256")
    actual = sha256_file(manifest_path)
    if recorded and recorded != actual:
        raise SystemExit(
            f"{source} was scored on manifest {recorded[:12]}..., but {manifest_path} is "
            f"{str(actual)[:12]}.... Predictions only line up with the manifest they came from."
        )

    parts, _ = prepare_fused_probe_data(manifest_path)
    rows = parts[split]
    absent = [c for c in KEY_COLUMNS if c not in rows.columns]
    if absent:
        raise SystemExit(f"{manifest_path} is missing column(s) {absent}")
    lvef = np.asarray(block["lvef"], dtype=float)
    if len(lvef) != len(rows) or not np.allclose(lvef, rows["lvef"].to_numpy(float), atol=1e-3):
        raise SystemExit(
            f"{source}: predictions do not line up with the {split} rows of {manifest_path} "
            f"({len(lvef)} predictions vs {len(rows)} rows, or the labels differ)."
        )

    cols = [*KEY_COLUMNS, *(c for c in OPTIONAL_COLUMNS if c in rows.columns)]
    out = rows[cols].rename(
        columns={
            "echo_study_id": "study_ref",
            "lvef": "recorded_lvef",
            "lvef_upper": "recorded_lvef_upper",
        }
    )
    out["prediction"] = np.asarray(block["prediction"], dtype=float).reshape(-1)
    out["residual"] = out["prediction"] - out["recorded_lvef"]
    return out


def load_cases(manifest_path: str | Path, predictions_path: str | Path, split: str = "test"):
    """One row per held-out study with its label and ``full``-condition prediction.

    ``predictions_path`` is either the ``missing_modality.json`` written by
    ``evaluate_missing_modality.py`` or the ``kfold_results.json`` written by
    ``run_kfold_cv.py``, whose provenance names every fold's manifest and result file.
    """
    manifest_path, predictions_path = Path(manifest_path), Path(predictions_path)
    payload = json.loads(predictions_path.read_text())
    folds = payload.get("provenance", {}).get("folds")
    if not folds:
        return _align(manifest_path, payload, split, str(predictions_path))

    if split != "test":
        raise SystemExit("k-fold predictions are out-of-fold test predictions; use --split test")
    frames = []
    for fold in folds:
        result, fold_manifest = (
            Path(fold["missing_modality_result_path"]),
            Path(fold["manifest_path"]),
        )
        for path in (result, fold_manifest):
            if not path.is_file():
                raise SystemExit(
                    f"fold {fold['fold']}: {path} not found. kfold_results.json stores paths "
                    "relative to the repo root, so run from there."
                )
        frame = _align(fold_manifest, json.loads(result.read_text()), "test", str(result))
        frames.append(frame.assign(fold=fold["fold"]))
    cases = pd.concat(frames, ignore_index=True)
    if cases["study_ref"].duplicated().any():
        raise SystemExit("a study is in more than one fold's test split; these are not OOF folds")
    known = set(pd.read_parquet(manifest_path, columns=["echo_study_id"])["echo_study_id"])
    if not set(cases["study_ref"]) <= known:
        raise SystemExit(f"the folds hold studies that are not in {manifest_path}")
    return cases


def select_cases(
    cases: pd.DataFrame,
    *,
    n_near: int = 20,
    n_error: int = 20,
    n_random: int = 10,
    near_low: float = 35.0,
    near_high: float = 45.0,
    seed: int = 42,
    n_practice: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (sample, practice, shortfalls).

    Strata do not overlap. A short stratum hands its shortfall to the random stratum. The
    sample is shuffled before case ids go on, so neither order nor id hints at the stratum.
    """
    if min(n_near, n_error, n_random, n_practice) < 0 or near_low > near_high:
        raise ValueError("stratum sizes must be >= 0 and near_low <= near_high")
    rng = np.random.default_rng(seed)
    pool = cases.reset_index(drop=True)
    shortfalls = {}

    def take(name: str, idx: np.ndarray, n: int) -> pd.DataFrame:
        nonlocal pool
        if len(idx) < n:
            shortfalls[name] = n - len(idx)
            log.warning("stratum %s is short: wanted %d, only %d available", name, n, len(idx))
        picked = pool.loc[idx[:n]].assign(stratum=name)
        pool = pool.drop(index=idx[:n])
        return picked

    lvef = pool["recorded_lvef"]
    near = take(
        "near_threshold", rng.permutation(pool.index[lvef.between(near_low, near_high)]), n_near
    )
    # stable sort, so ties in |residual| fall back to manifest order instead of platform luck
    by_error = pool["residual"].abs().sort_values(ascending=False, kind="stable").index.to_numpy()
    error = take("large_error", by_error, n_error)
    random = take("random", rng.permutation(pool.index), n_random + sum(shortfalls.values()))

    sample = pd.concat([near, error, random])
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "case_id", [f"A{i:02d}" for i in range(1, len(sample) + 1)])

    practice = pool.loc[rng.permutation(pool.index)[:n_practice]].reset_index(drop=True)
    practice.insert(0, "case_id", [f"P{i:02d}" for i in range(1, len(practice) + 1)])
    return sample, practice, shortfalls
