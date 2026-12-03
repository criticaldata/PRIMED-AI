"""Regression tests for the six silent Task B bugs in issue #112 (M14).

Every embedding here is seeded noise and every label is made up, so nothing in this
file is a result.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from primed_ai.data.valvular_dataset import (
    ValvularMultimodalDataset,
    collate_valvular_batch,
    create_valvular_dataloaders,
    embedding_array,
    paired_rows,
)
from primed_ai.probes.neural_valvular import ConcatMLPValvularProbe, CrossAttentionValvularProbe
from primed_ai.probes.valvular import (
    VALVULAR_TARGETS,
    MultiTargetValvularClassifier,
    auroc_safe,
    bootstrap_ci,
    label_arrays,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.train_valvular_neural_probes as neural_script  # noqa: E402
import scripts.train_valvular_probes as linear_script  # noqa: E402

TARGETS = [t for t, _ in VALVULAR_TARGETS]
ECHO_DIM, ECG_DIM = 12, 8


def make_manifest(n_subjects=60, studies_per_subject=2, seed=0, clip_level=False):
    """Noise manifest with several studies per patient and patient-level splits."""
    rng = np.random.default_rng(seed)
    n = n_subjects * studies_per_subject
    subject = np.repeat(np.arange(1000, 1000 + n_subjects), studies_per_subject)
    split_of_subject = np.array(["train"] * 36 + ["val"] * 12 + ["test"] * 12)
    echo = []
    for _ in range(n):
        if clip_level:
            echo.append(list(rng.normal(size=(int(rng.integers(1, 5)), ECHO_DIM)).astype("f4")))
        else:
            echo.append(rng.normal(size=ECHO_DIM).astype("f4"))
    df = pd.DataFrame(
        {
            "subject_id": subject,
            "split": np.repeat(split_of_subject[:n_subjects], studies_per_subject),
            "echo_embedding": echo,
            "ecg_embedding": [rng.normal(size=ECG_DIM).astype("f4") for _ in range(n)],
            "sex": rng.choice(["M", "F"], n),
            "age": rng.uniform(30, 90, n),
            "race": "X",
        }
    )
    for t in TARGETS:
        df[t] = rng.random(n) < 0.4
        df[t.replace("moderate_or_severe", "grade")] = rng.integers(0, 4, n)
    return df


# --- 1. missing labels -----------------------------------------------------------------


@pytest.mark.parametrize("missing", [np.nan, None, pd.NA])
def test_missing_label_is_neither_class(missing):
    y, known = label_arrays(pd.Series([True, False, missing, 1, 0], dtype=object))

    assert known.tolist() == [True, True, False, True, True]
    assert y.tolist() == [True, False, False, True, False]


def test_label_arrays_reads_float_and_nullable_columns():
    for column in (pd.Series([1.0, np.nan, 0.0]), pd.array([True, None, False], dtype="boolean")):
        y, known = label_arrays(column)
        assert known.tolist() == [True, False, True]
        assert y.tolist() == [True, False, False]


def test_label_arrays_rejects_non_binary_values():
    with pytest.raises(ValueError, match="other than 0/1"):
        label_arrays([0, 1, 2])


def test_dataset_does_not_turn_a_missing_label_into_a_class():
    df = make_manifest()
    df[TARGETS[0]] = df[TARGETS[0]].astype(object)
    df.loc[0, TARGETS[0]] = np.nan
    df.loc[1, TARGETS[0]] = None

    ds = ValvularMultimodalDataset(df)

    for idx in (0, 1):
        assert ds[idx]["label_known"].tolist() == [False, True, True]
        assert ds[idx]["labels"][0].item() == 0.0
    assert ds[2]["label_known"].all()
    batch = collate_valvular_batch([ds[0], ds[1], ds[2]])
    assert batch.label_known.shape == (3, 3)
    assert batch.label_known[:, 0].tolist() == [False, False, True]


def test_dataset_refuses_a_manifest_without_a_target_column():
    with pytest.raises(KeyError, match=TARGETS[2]):
        ValvularMultimodalDataset(make_manifest().drop(columns=[TARGETS[2]]))


def test_classifier_leaves_unlabelled_rows_out_of_fit_and_metrics():
    rng = np.random.default_rng(1)
    n = 120
    X = rng.normal(size=(n, 6))
    y = (X[:, 0] > 0).astype(float)
    X[:, 0] += 3 * y  # separable on the labelled rows
    y_missing = y.copy()
    y_missing[:40] = np.nan  # would all become positives under astype(bool)
    y_dict = {t: y_missing for t in TARGETS}

    clf = MultiTargetValvularClassifier(cv=3).fit(X, y_dict, groups=np.arange(n))
    res = clf.evaluate(X, y_dict, n_bootstrap=20)[TARGETS[0]]

    assert clf.n_missing_label_[TARGETS[0]] == 40
    assert res.label_known.sum() == 80 and len(res.probabilities) == n
    assert res.prevalence == pytest.approx(y[40:].mean())
    assert res.to_dict()["n"] == 80 and res.to_dict()["n_missing_label"] == 40
    assert res.auroc > 0.95


def test_missing_label_adds_nothing_to_the_neural_loss():
    torch.manual_seed(0)
    out = {k: torch.randn(4, requires_grad=True) for k, _, _ in neural_script.TARGET_KEYS}
    out.update(
        {k: torch.randn(4, 4) for k in ("as_grade_logits", "mr_grade_logits", "tr_grade_logits")}
    )
    labels = torch.tensor([[1.0, 0.0, 1.0]] * 4)
    grades = -torch.ones(4, 3)
    bce, ce = torch.nn.BCEWithLogitsLoss(), torch.nn.CrossEntropyLoss()
    known = torch.ones(4, 3, dtype=torch.bool)
    known[:2, 0] = False

    loss = neural_script.compute_multitask_loss(out, labels, grades, bce, ce, label_known=known)
    flipped = labels.clone()
    flipped[:2, 0] = 0.0  # the unlabelled entries: their value must not matter
    same = neural_script.compute_multitask_loss(out, flipped, grades, bce, ce, label_known=known)

    assert torch.equal(loss, same)
    nothing = neural_script.compute_multitask_loss(
        out, labels, grades, bce, ce, label_known=torch.zeros(4, 3, dtype=torch.bool)
    )
    assert nothing.item() == 0.0
    nothing.backward()  # still attached to the graph


def test_grade_loss_skips_rows_without_a_label_for_that_valve():
    torch.manual_seed(0)
    out = {k: torch.zeros(4) for k, _, _ in neural_script.TARGET_KEYS}
    out.update(
        {k: torch.randn(4, 4) for k in ("as_grade_logits", "mr_grade_logits", "tr_grade_logits")}
    )
    labels = torch.zeros(4, 3)
    grades = -torch.ones(4, 3)
    grades[:, 0] = torch.tensor([0.0, 3.0, 1.0, 2.0])  # AS grades on every row
    bce, ce = torch.nn.BCEWithLogitsLoss(), torch.nn.CrossEntropyLoss()
    known = torch.ones(4, 3, dtype=torch.bool)
    known[:2, 0] = False  # the first two studies have no AS label

    loss = neural_script.compute_multitask_loss(out, labels, grades, bce, ce, label_known=known)
    changed = grades.clone()
    changed[:2, 0] = torch.tensor([2.0, 0.0])  # grades on the unlabelled rows must not matter
    same = neural_script.compute_multitask_loss(out, labels, changed, bce, ce, label_known=known)
    moved = grades.clone()
    moved[2, 0] = 3.0  # a grade on a labelled row does
    other = neural_script.compute_multitask_loss(out, labels, moved, bce, ce, label_known=known)

    assert torch.equal(loss, same)
    assert not torch.equal(loss, other)


# --- 2. masking and the scaler ---------------------------------------------------------


def test_masked_modality_is_zero_in_standardized_space():
    rng = np.random.default_rng(2)
    n = 200
    echo = rng.normal(loc=5.0, scale=2.0, size=(n, 4))  # far from zero, like real embeddings
    ecg = rng.normal(loc=-3.0, scale=0.5, size=(n, 3))
    X = np.concatenate([echo, ecg], axis=1)
    y_dict = {t: rng.random(n) < 0.4 for t in TARGETS}
    clf = MultiTargetValvularClassifier(cv=3).fit(X, y_dict, groups=np.arange(n))
    echo_cols = np.arange(4)

    masked = clf.predict_proba(X, masked_columns=echo_cols)

    # the masked block contributes nothing, so any echo values give the same prediction
    other = X.copy()
    other[:, :4] = rng.normal(size=(n, 4)) * 100
    np.testing.assert_allclose(
        masked[TARGETS[0]], clf.predict_proba(other, masked_columns=echo_cols)[TARGETS[0]]
    )
    # and it equals mean imputation, not the old raw-zero input
    at_mean = X.copy()
    at_mean[:, :4] = clf.scaler.mean_[:4]
    np.testing.assert_allclose(masked[TARGETS[0]], clf.predict_proba(at_mean)[TARGETS[0]])
    raw_zero = X.copy()
    raw_zero[:, :4] = 0.0
    assert not np.allclose(clf.scaler.transform(raw_zero)[:, :4], 0.0)
    np.testing.assert_array_equal(X[:, :4], echo)  # caller's array untouched


# --- 3. inner CV -----------------------------------------------------------------------


def test_inner_cv_never_splits_a_subject():
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(40), 3)  # three studies per patient
    y = np.repeat(rng.random(40) < 0.4, 3)
    clf = MultiTargetValvularClassifier(cv=5)

    splits = clf._inner_splits(y, groups, TARGETS[0])

    assert len(splits) == 5
    for train, val in splits:
        assert not set(groups[train]) & set(groups[val])
        assert y[val].any() and (~y[val]).any()


def test_fit_requires_groups():
    X = np.zeros((4, 2))
    with pytest.raises(TypeError):
        MultiTargetValvularClassifier().fit(X, {})
    with pytest.raises(ValueError, match="groups has 3 entries for 4 rows"):
        MultiTargetValvularClassifier().fit(X, {}, groups=np.arange(3))


def test_inner_cv_uses_fewer_folds_when_positive_subjects_are_scarce(caplog):
    rng = np.random.default_rng(4)
    n = 60
    y = np.zeros(n, dtype=bool)
    y[:3] = True  # three positive patients, cv=5
    clf = MultiTargetValvularClassifier(cv=5)

    with caplog.at_level("WARNING", logger="valvular_probes"):
        clf.fit(rng.normal(size=(n, 4)), {TARGETS[0]: y}, groups=np.arange(n))

    assert clf.cv_folds_[TARGETS[0]] == 3
    assert "3-fold inner CV instead of 5" in caplog.text
    # every fold scored an AUROC, so C was chosen on real numbers
    assert np.isfinite(np.asarray(clf.models[TARGETS[0]].scores_[True])).all()


def test_inner_cv_stops_when_one_subject_holds_every_positive():
    y = np.zeros(30, dtype=bool)
    y[:3] = True
    groups = np.arange(30)
    groups[:3] = 0  # the three positive studies are one patient
    with pytest.raises(ValueError, match="1 positive and 27 negative subjects"):
        MultiTargetValvularClassifier(cv=5).fit(np.zeros((30, 2)), {TARGETS[0]: y}, groups=groups)


# --- 4. bootstrap counters -------------------------------------------------------------


def test_bootstrap_ci_counts_discarded_replicates():
    rng = np.random.default_rng(5)
    y = np.zeros(12, dtype=bool)
    y[0] = True  # about a third of resamples draw no positive

    res = bootstrap_ci(y, rng.random(12), auroc_safe, n_bootstrap=200, seed=0)

    assert res["n_bootstrap"] == 200
    assert res["n_replicates"] + res["n_discarded"] == 200
    assert 30 < res["n_discarded"] < 110
    assert res["ci95"][0] <= res["ci95"][1]


def test_bootstrap_ci_reports_an_interval_with_no_valid_replicate():
    res = bootstrap_ci(np.ones(8, dtype=bool), np.linspace(0, 1, 8), auroc_safe, n_bootstrap=50)

    assert res["n_replicates"] == 0 and res["n_discarded"] == 50
    assert np.isnan(res["ci95"]).all()


def test_evaluation_result_carries_bootstrap_counts():
    rng = np.random.default_rng(6)
    n = 80
    X = rng.normal(size=(n, 4))
    y_dict = {t: rng.random(n) < 0.4 for t in TARGETS}
    clf = MultiTargetValvularClassifier(cv=2).fit(X, y_dict, groups=np.arange(n))

    out = clf.evaluate(X, y_dict, n_bootstrap=30)[TARGETS[1]].to_dict()

    assert out["n_bootstrap"] == 30
    assert out["n_auroc_replicates"] + out["n_auroc_discarded"] == 30


# --- 5. clip-level echo ----------------------------------------------------------------


def test_clip_level_manifest_round_trips_through_parquet(tmp_path):
    path = tmp_path / "clips.parquet"
    make_manifest(clip_level=True).to_parquet(path, index=False)
    df = pd.read_parquet(path)

    assert df["echo_embedding"].iloc[0].dtype == object  # what broke np.asarray(dtype=float32)
    assert embedding_array(df["echo_embedding"].iloc[0]).shape[1] == ECHO_DIM
    assert len(paired_rows(df)) == len(df)


def test_collate_pads_ragged_clips_and_marks_the_padding():
    df = make_manifest(clip_level=True)
    df.at[0, "echo_embedding"] = list(np.ones((2, ECHO_DIM), dtype="f4"))
    df.at[1, "echo_embedding"] = list(np.ones((5, ECHO_DIM), dtype="f4"))
    ds = ValvularMultimodalDataset(df)

    batch = collate_valvular_batch([ds[0], ds[1]])

    assert batch.echo_emb.shape == (2, 5, ECHO_DIM)
    assert batch.echo_mask.tolist() == [[False, False, True, True, True], [False] * 5]
    assert torch.all(batch.echo_emb[0, 2:] == 0)


def test_collate_keeps_study_level_batches_two_dimensional():
    ds = ValvularMultimodalDataset(make_manifest())

    batch = collate_valvular_batch([ds[0], ds[1]])

    assert batch.echo_emb.shape == (2, ECHO_DIM)
    assert batch.echo_mask is None


@pytest.mark.parametrize("probe", ["concat_mlp", "cross_attn"])
def test_padding_does_not_change_a_prediction(probe):
    """A study must score the same alone as next to a longer study in the batch."""
    torch.manual_seed(0)
    if probe == "concat_mlp":
        model = ConcatMLPValvularProbe(echo_dim=ECHO_DIM, ecg_dim=ECG_DIM, hidden_dim=16)
    else:
        model = CrossAttentionValvularProbe(
            embed_dim=16, echo_dim=ECHO_DIM, ecg_dim=ECG_DIM, n_heads=2, hidden_dim=16
        )
    model.eval()
    df = make_manifest(clip_level=True)
    df.at[0, "echo_embedding"] = list(
        np.random.default_rng(0).normal(size=(2, ECHO_DIM)).astype("f4")
    )
    df.at[1, "echo_embedding"] = list(
        np.random.default_rng(1).normal(size=(5, ECHO_DIM)).astype("f4")
    )
    ds = ValvularMultimodalDataset(df)
    alone = collate_valvular_batch([ds[0]])
    padded = collate_valvular_batch([ds[0], ds[1]])

    with torch.no_grad():
        ref = model(alone.echo_emb, alone.ecg_emb, echo_mask=alone.echo_mask)["as_logits"]
        got = model(padded.echo_emb, padded.ecg_emb, echo_mask=padded.echo_mask)["as_logits"]
        unmasked = model(padded.echo_emb, padded.ecg_emb)["as_logits"]

    torch.testing.assert_close(got[0], ref[0], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(unmasked[0], ref[0], atol=1e-5)  # the mask is what does it


def test_a_row_without_a_modality_never_reaches_a_batch():
    df = make_manifest()
    df.at[0, "echo_embedding"] = None

    with pytest.raises(ValueError, match="1 row"):
        ValvularMultimodalDataset(df)
    assert len(ValvularMultimodalDataset(paired_rows(df))) == len(df) - 1


def test_dataset_masking_keeps_the_clip_shape():
    """mask_modality zeroes the clips it has; it does not collapse them to one vector."""
    df = make_manifest(clip_level=True)
    df.at[0, "echo_embedding"] = list(np.ones((3, ECHO_DIM), dtype="f4"))
    item = ValvularMultimodalDataset(df, mask_modality="echo")[0]

    assert item["echo_emb"].shape == (3, ECHO_DIM)
    assert torch.all(item["echo_emb"] == 0) and item["has_echo"] is False
    assert torch.any(item["ecg_emb"] != 0) and item["has_ecg"] is True


def test_linear_script_pools_clip_level_echo():
    kept, ecg, echo = linear_script.load_embeddings(make_manifest(clip_level=True))

    assert echo.shape == (len(kept), ECHO_DIM)
    assert ecg.shape == (len(kept), ECG_DIM)
    first = np.stack(kept["echo_embedding"].iloc[0]).mean(axis=0)
    np.testing.assert_allclose(echo[0], first, rtol=1e-6)


# --- 6. neural training loop -----------------------------------------------------------


def _loaders(tmp_path, df):
    path = tmp_path / "manifest.parquet"
    df.to_parquet(path, index=False)
    return path, create_valvular_dataloaders(path, batch_size=16)


def test_validation_scoring_does_not_bootstrap(tmp_path, monkeypatch):
    _, loaders = _loaders(tmp_path, make_manifest())
    model = ConcatMLPValvularProbe(echo_dim=ECHO_DIM, ecg_dim=ECG_DIM, hidden_dim=16)

    def boom(*args, **kwargs):
        raise AssertionError("bootstrap ran during validation scoring")

    monkeypatch.setattr(neural_script, "bootstrap_ci", boom)
    out = neural_script.evaluate_model_on_split(model, loaders["val"], torch.device("cpu"))

    assert "auroc_ci95" not in out["metrics"][TARGETS[0]]
    assert np.isfinite(out["metrics"][TARGETS[0]]["auroc"])


def test_test_scoring_reports_bootstrap_counts(tmp_path):
    _, loaders = _loaders(tmp_path, make_manifest())
    model = ConcatMLPValvularProbe(echo_dim=ECHO_DIM, ecg_dim=ECG_DIM, hidden_dim=16)

    out = neural_script.evaluate_model_on_split(
        model, loaders["test"], torch.device("cpu"), n_bootstrap=25
    )

    m = out["metrics"][TARGETS[0]]
    assert m["n_auroc_replicates"] + m["n_auroc_discarded"] == m["n_bootstrap"] == 25


def test_selection_score_skips_a_single_class_target():
    metrics = {t: {"auroc": a} for t, a in zip(TARGETS, [0.7, float("nan"), 0.6])}

    assert neural_script.selection_score(metrics) == pytest.approx(0.65)
    with pytest.raises(SystemExit, match="no validation target has both classes"):
        neural_script.selection_score({t: {"auroc": float("nan")} for t in TARGETS})


def test_missing_age_stays_missing():
    df = make_manifest()
    df.loc[0, "age"] = np.nan

    assert np.isnan(ValvularMultimodalDataset(df)[0]["age"])
    assert np.isnan(ValvularMultimodalDataset(df.drop(columns=["age"]))[1]["age"])


@pytest.mark.parametrize("model", ["concat_mlp", "cross_attn"])
def test_neural_script_runs_with_a_single_class_validation_target(tmp_path, monkeypatch, model):
    """Clip-level echo, unlabelled rows, and a target with no positive in validation.

    Before the fix this run never wrote a checkpoint and ended in FileNotFoundError.
    """
    df = make_manifest(clip_level=True)
    df.loc[df["split"] == "val", TARGETS[0]] = False
    df[TARGETS[1]] = df[TARGETS[1]].astype(object)
    df.loc[df.index[::7], TARGETS[1]] = None
    path = tmp_path / "manifest.parquet"
    df.to_parquet(path, index=False)
    out_dir = tmp_path / "out"

    def small(cls):
        def build(**kwargs):
            kwargs.update(echo_dim=ECHO_DIM, ecg_dim=ECG_DIM, hidden_dim=16)
            if "embed_dim" in kwargs:
                kwargs.update(embed_dim=16, n_heads=2)
            return cls(**kwargs)

        return build

    monkeypatch.setattr(neural_script, "ConcatMLPValvularProbe", small(ConcatMLPValvularProbe))
    monkeypatch.setattr(
        neural_script, "CrossAttentionValvularProbe", small(CrossAttentionValvularProbe)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--manifest", str(path), "--out-dir", str(out_dir), "--model", model]
        + ["--epochs", "2", "--batch-size", "16", "--n-bootstrap", "20"],
    )

    neural_script.main()

    assert (out_dir / f"valvular_{model}.pt").is_file()
    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert "zeros" in metrics["missing_modality_masking"]
    full = metrics["full_multimodal"]
    assert full[TARGETS[1]]["n_missing_label"] > 0
    assert full[TARGETS[0]]["n_auroc_replicates"] + full[TARGETS[0]]["n_auroc_discarded"] == 20
    # 12 test patients with 2 studies each; intervals resample the patients
    assert metrics["n_test"] == 24 and metrics["n_test_patients"] == 12
    assert full[TARGETS[0]]["resampling_unit"] == "patient"
    assert full[TARGETS[0]]["n_patients"] == 12


def test_linear_script_runs_end_to_end(tmp_path, monkeypatch):
    df = make_manifest(n_subjects=60, studies_per_subject=3)
    df[TARGETS[2]] = df[TARGETS[2]].astype(object)
    df.loc[df.index[::9], TARGETS[2]] = None
    path = tmp_path / "manifest.parquet"
    df.to_parquet(path, index=False)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--manifest", str(path), "--out-dir", str(out_dir), "--logs-dir", str(tmp_path)],
    )

    linear_script.main()

    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["inner_cv"]["folds"]["fused_multimodal"][TARGETS[0]] == 5
    assert metrics["n_train_rows_without_label"][TARGETS[2]] > 0
    for block in ("fused_multimodal", "missing_modality_drop_echo", "missing_modality_drop_ecg"):
        row = metrics[block][TARGETS[2]]
        assert row["n_missing_label"] > 0
        assert row["n_auroc_replicates"] + row["n_auroc_discarded"] == row["n_bootstrap"]
        assert row["resampling_unit"] == "patient"
    # 12 test patients with 3 studies each
    assert metrics["n_test"] == 36 and metrics["n_test_patients"] == 12
    assert metrics["ecg_only"][TARGETS[0]]["n_patients"] == 12
    assert (out_dir / "fairness_audit.json").is_file()
