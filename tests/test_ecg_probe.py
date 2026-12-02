# Unit tests for the ECG-only probe (M06) on synthetic data.

import numpy as np
import pandas as pd
import pytest

from primed_ai.probes.ecg_only import _canon, inner_cv_splits, load_dataset, run


def _make_data(tmp_path, n=300, dim=16, seed=0):
    """Synthetic cohort + per-record embeddings with a planted LVEF signal."""
    rng = np.random.default_rng(seed)
    n_subj = int(n / 1.2)  # ~1.2 records/subject so some subjects repeat
    subj = rng.integers(10_000_000, 99_999_999, size=n_subj)
    paths, recs, subs = [], [], []
    for i in range(n):
        s = int(subj[i % n_subj])
        rec = 40_000_000 + i
        subs.append(s)
        recs.append(rec)
        paths.append(f"files/p{str(s)[:4]}/p{s}/s{rec}/{rec}")
    coh = pd.DataFrame({"subject_id": subs, "ecg_record_id": recs, "ecg_path": paths})

    weight = rng.standard_normal(dim)
    emb_mat = rng.standard_normal((n, dim))
    with np.errstate(all="ignore"):  # spurious numpy/Accelerate matmul warnings on darwin
        z = (emb_mat @ weight) / np.sqrt(dim)
    coh["lvef"] = np.clip(50 + 15 * z + rng.standard_normal(n) * 2, 5, 95)  # strong signal
    coh["ef_le_40"] = coh["lvef"] <= 40

    uniq = pd.unique(coh["subject_id"])
    rng.shuffle(uniq)
    ntr, nva = int(len(uniq) * 0.7), int(len(uniq) * 0.1)
    smap = {
        s: ("train" if i < ntr else "val" if i < ntr + nva else "test") for i, s in enumerate(uniq)
    }
    coh["split"] = coh["subject_id"].map(smap)

    emb = pd.DataFrame(emb_mat, columns=[f"ve{i:04d}" for i in range(dim)])
    emb.insert(0, "filename", coh["ecg_path"].values)
    cpath, epath = tmp_path / "cohort.parquet", tmp_path / "emb.csv"
    coh.to_parquet(cpath)
    emb.to_csv(epath, index=False)
    return cpath, epath


def test_canon_handles_path_s_and_bare():
    assert _canon("files/p1002/p10024736/s42282815/42282815") == "42282815"
    assert _canon("s42282815") == "42282815"
    assert _canon(42282815) == "42282815"


def test_load_drops_nonfinite(tmp_path):
    cpath, epath = _make_data(tmp_path)
    emb = pd.read_csv(epath)
    emb.loc[0, "ve0000"] = np.nan
    emb.to_csv(epath, index=False)
    df, ve, n_dropped = load_dataset(cpath, epath)
    assert n_dropped == 1
    assert len(ve) == 16
    assert np.isfinite(df[ve].to_numpy()).all()


def test_no_subject_leakage_in_splits(tmp_path):
    cpath, _ = _make_data(tmp_path)
    coh = pd.read_parquet(cpath)
    assert (coh.groupby("subject_id")["split"].nunique() == 1).all()


def test_run_beats_baseline_and_saves(tmp_path):
    cpath, epath = _make_data(tmp_path)
    out = tmp_path / "probes" / "ecg_only"
    res = run(cpath, epath, out_dir=out, n_bootstrap=200)
    assert (out / "results.json").is_file()
    assert (out / "ecg_only.joblib").is_file()
    t = res["splits"]["test"]
    assert t["ridge_mae"] < t["baseline_mae"]  # planted signal -> beats mean baseline
    assert t["ef40_auroc_from_regression"] > 0.6  # and discriminates EF<=40


def test_inner_cv_never_splits_a_patient():
    rng = np.random.default_rng(1)
    groups = rng.integers(0, 60, size=240)  # repeat studies per patient
    gate = rng.random(240) < 0.25
    ridge_cv, gate_cv = inner_cv_splits(gate, groups, seed=42)
    for splits in (ridge_cv, gate_cv):
        assert len(splits) == 5
        covered = np.zeros(len(groups), dtype=int)
        for tr, va in splits:
            assert not set(groups[tr]) & set(groups[va])
            covered[va] += 1
        assert (covered == 1).all()  # every row validated exactly once


def test_inner_cv_needs_enough_patients():
    with pytest.raises(ValueError, match="at least 5 training patients"):
        inner_cv_splits(np.array([0, 1, 0, 1]), np.array([1, 1, 2, 2]), seed=0)


def test_selection_does_not_depend_on_row_order(tmp_path):
    cpath, epath = _make_data(tmp_path)
    shuffled = pd.read_parquet(cpath).sample(frac=1.0, random_state=7).reset_index(drop=True)
    spath = tmp_path / "cohort_shuffled.parquet"
    shuffled.to_parquet(spath)
    a = run(cpath, epath, out_dir=tmp_path / "a", n_bootstrap=50)
    b = run(spath, epath, out_dir=tmp_path / "b", n_bootstrap=50)
    assert a["ridge_alpha"] == b["ridge_alpha"]
    assert a["logreg_C"] == b["logreg_C"]


def test_results_record_grouped_inner_cv(tmp_path):
    cpath, epath = _make_data(tmp_path)
    res = run(cpath, epath, out_dir=tmp_path / "out", n_bootstrap=50)
    cv = res["inner_cv"]
    assert cv["unit"] == "subject_id"
    assert cv["ridge"].startswith("GroupKFold") and cv["logreg"].startswith("StratifiedGroupKFold")
    coh = pd.read_parquet(cpath)
    assert cv["n_train_patients"] == coh.loc[coh["split"] == "train", "subject_id"].nunique()


def test_missing_subject_id_is_refused(tmp_path):
    cpath, epath = _make_data(tmp_path)
    coh = pd.read_parquet(cpath).drop(columns=["subject_id"])
    coh.to_parquet(cpath)
    with pytest.raises(ValueError, match="subject_id"):
        run(cpath, epath, out_dir=tmp_path / "out", n_bootstrap=10)
