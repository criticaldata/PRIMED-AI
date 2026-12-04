"""Patient-level bootstrap for the Task B AUROC intervals (#115 review, after #118).

Every score and label here is seeded noise, so nothing in this file is a result.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from primed_ai.data.valvular_dataset import ValvularMultimodalDataset
from primed_ai.probes.valvular import (
    VALVULAR_TARGETS,
    MultiTargetValvularClassifier,
    auroc_safe,
    bootstrap_ci,
)

TARGETS = [t for t, _ in VALVULAR_TARGETS]


def old_row_bootstrap(y_true, y_score, n_bootstrap, seed):
    """The row-level loop bootstrap_ci ran before patient-level resampling."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        val = auroc_safe(y_true[idx], y_score[idx])
        if not np.isnan(val):
            scores.append(val)
    return scores


def noise(n, seed, prevalence=0.3):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < prevalence
    return y, rng.random(n) + 0.4 * y


def test_without_groups_the_draws_are_the_old_row_draws():
    y, s = noise(60, seed=1)
    old = old_row_bootstrap(y, s, n_bootstrap=300, seed=7)

    res = bootstrap_ci(y, s, auroc_safe, n_bootstrap=300, seed=7)

    assert res["ci95"] == [
        round(float(np.percentile(old, 2.5)), 4),
        round(float(np.percentile(old, 97.5)), 4),
    ]
    assert res["n_replicates"] == len(old)
    assert res["resampling_unit"] == "row"
    assert res["n_patients"] is None


def test_one_study_per_patient_gives_the_row_level_interval():
    y, s = noise(60, seed=2)
    ids = np.arange(5000, 5060)[::-1]  # ids in any order; groups follow row order

    by_row = bootstrap_ci(y, s, auroc_safe, n_bootstrap=300, seed=3)
    by_patient = bootstrap_ci(y, s, auroc_safe, n_bootstrap=300, seed=3, groups=ids)

    assert by_patient["ci95"] == by_row["ci95"]
    assert by_patient["resampling_unit"] == "patient"
    assert by_patient["n_patients"] == 60


def test_a_drawn_patient_brings_all_of_its_studies():
    sizes = np.array([1, 2, 3, 4, 1, 2, 3, 1, 1, 2])
    groups = np.repeat(np.arange(len(sizes)), sizes)
    rng = np.random.default_rng(0)
    groups = groups[rng.permutation(len(groups))]  # a patient's studies need not be adjacent
    y = np.arange(len(groups)) % 2 == 0
    seen = []

    def metric(y_rs, patient_rs):
        counts = pd.Series(patient_rs.astype(int)).value_counts()
        seen.append(all(c % sizes[p] == 0 for p, c in counts.items()))
        return 0.5

    res = bootstrap_ci(y, groups.astype(float), metric, n_bootstrap=200, seed=1, groups=groups)

    assert res["n_replicates"] == 200
    assert len(seen) == 200 and all(seen)


def test_repeat_studies_widen_the_interval_to_the_one_study_value():
    """Two identical studies per patient carry no more evidence than one.

    Resampling patients gives the interval of the one-study data exactly; resampling
    studies counts each patient twice and comes out narrower.
    """
    y, s = noise(50, seed=4)
    y2, s2, ids2 = np.repeat(y, 2), np.repeat(s, 2), np.repeat(np.arange(50), 2)

    single = bootstrap_ci(y, s, auroc_safe, n_bootstrap=500, seed=5)
    by_patient = bootstrap_ci(y2, s2, auroc_safe, n_bootstrap=500, seed=5, groups=ids2)
    by_row = bootstrap_ci(y2, s2, auroc_safe, n_bootstrap=500, seed=5)

    assert by_patient["ci95"] == single["ci95"]

    def width(r):
        return r["ci95"][1] - r["ci95"][0]

    assert width(by_row) < width(by_patient)


def test_missing_patient_id_is_an_error():
    y, s = noise(10, seed=6)
    ids = np.arange(10).astype(float)
    ids[3] = np.nan

    with pytest.raises(ValueError, match="missing ids"):
        bootstrap_ci(y, s, auroc_safe, n_bootstrap=10, groups=ids)
    with pytest.raises(ValueError, match="9 entries for 10 rows"):
        bootstrap_ci(y, s, auroc_safe, n_bootstrap=10, groups=np.arange(9))


def test_evaluate_resamples_patients_among_the_labelled_rows():
    rng = np.random.default_rng(8)
    n = 90
    X = rng.normal(size=(n, 4))
    ids = np.repeat(np.arange(30), 3)
    y_dict = {t: (rng.random(n) < 0.4).astype(object) for t in TARGETS}
    y_dict[TARGETS[2]][:3] = None  # patient 0 has no TR label on any study
    clf = MultiTargetValvularClassifier(cv=2).fit(X, y_dict, groups=ids)

    out = clf.evaluate(X, y_dict, n_bootstrap=30, groups=ids)
    row_level = clf.evaluate(X, y_dict, n_bootstrap=30)

    assert out[TARGETS[0]].to_dict()["n_patients"] == 30
    tr = out[TARGETS[2]].to_dict()
    assert tr["resampling_unit"] == "patient"
    assert tr["n_patients"] == 29 and tr["n"] == 87
    assert row_level[TARGETS[2]].to_dict()["resampling_unit"] == "row"
    with pytest.raises(ValueError, match="89 entries for 90 rows"):
        clf.evaluate(X, y_dict, n_bootstrap=5, groups=ids[:-1])


def _manifest(n=8):
    rng = np.random.default_rng(9)
    df = pd.DataFrame(
        {
            "subject_id": np.arange(n) // 2,
            "echo_embedding": [rng.normal(size=4).astype("f4") for _ in range(n)],
            "ecg_embedding": [rng.normal(size=3).astype("f4") for _ in range(n)],
        }
    )
    for t in TARGETS:
        df[t] = rng.random(n) < 0.5
    return df


def test_dataset_keeps_the_patient_id():
    item = ValvularMultimodalDataset(_manifest())[5]

    assert item["subject_id"] == 2
    assert isinstance(item["echo_emb"], torch.Tensor)


def test_dataset_refuses_rows_without_a_patient_id():
    """subject_id used to default to 0, which made every row one patient."""
    with pytest.raises(KeyError, match="subject_id"):
        ValvularMultimodalDataset(_manifest().drop(columns=["subject_id"]))
    df = _manifest()
    df["subject_id"] = df["subject_id"].astype(float)
    df.loc[2, "subject_id"] = np.nan
    with pytest.raises(ValueError, match="1 row"):
        ValvularMultimodalDataset(df)
