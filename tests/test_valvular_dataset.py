"""Unit tests for Task B Valvular Dataset, DataLoader, and Manifest Builder."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from primed_ai.data.valvular_dataset import (
    ValvularMultimodalDataset,
    create_valvular_dataloaders,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_valvular_manifest import build_valvular_manifest  # noqa: E402


@pytest.fixture
def dummy_valvular_df():
    rng = np.random.default_rng(42)
    n = 20
    return pd.DataFrame(
        {
            "subject_id": np.arange(100, 100 + n),
            "split": ["train"] * 14 + ["val"] * 2 + ["test"] * 4,
            "as_moderate_or_severe": rng.choice([False, True], n),
            "mr_moderate_or_severe": rng.choice([False, True], n),
            "tr_moderate_or_severe": rng.choice([False, True], n),
            "as_grade": rng.choice([0, 1, 2, 3], n),
            "mr_grade": rng.choice([0, 1, 2, 3], n),
            "tr_grade": rng.choice([0, 1, 2, 3], n),
            "echo_embedding": [
                rng.normal(0, 1, 1024).astype(np.float32).tolist() for _ in range(n)
            ],
            "ecg_embedding": [rng.normal(0, 1, 768).astype(np.float32).tolist() for _ in range(n)],
            "sex": ["M", "F"] * (n // 2),
            "age": np.linspace(30, 80, n),
            "race": ["WHITE"] * n,
        }
    )


def test_valvular_dataset_shapes_and_splits(dummy_valvular_df):
    train_ds = ValvularMultimodalDataset(dummy_valvular_df, split="train")
    assert len(train_ds) == 14

    item = train_ds[0]
    assert item["echo_emb"].shape == (1024,)
    assert item["ecg_emb"].shape == (768,)
    assert item["labels"].shape == (3,)
    assert item["grades"].shape == (3,)
    assert item["has_echo"] is True
    assert item["has_ecg"] is True


def test_valvular_missing_modality_dropout(dummy_valvular_df):
    # Mask echo
    ds_drop_echo = ValvularMultimodalDataset(dummy_valvular_df, mask_modality="echo")
    item = ds_drop_echo[0]
    assert torch.all(item["echo_emb"] == 0)
    assert not torch.all(item["ecg_emb"] == 0)
    assert item["has_echo"] is False
    assert item["has_ecg"] is True

    # Mask ecg
    ds_drop_ecg = ValvularMultimodalDataset(dummy_valvular_df, mask_modality="ecg")
    item2 = ds_drop_ecg[0]
    assert not torch.all(item2["echo_emb"] == 0)
    assert torch.all(item2["ecg_emb"] == 0)
    assert item2["has_echo"] is True
    assert item2["has_ecg"] is False


def test_collate_and_dataloader(dummy_valvular_df, tmp_path):
    parquet_path = tmp_path / "test_manifest.parquet"
    dummy_valvular_df.to_parquet(parquet_path, index=False)

    loaders = create_valvular_dataloaders(parquet_path, batch_size=4)
    assert "train" in loaders
    assert "val" in loaders
    assert "test" in loaders

    for batch in loaders["train"]:
        assert batch.echo_emb.shape == (4, 1024)
        assert batch.ecg_emb.shape == (4, 768)
        assert batch.labels.shape == (4, 3)
        assert batch.grades.shape == (4, 3)
        break


def test_dataloaders_drop_rows_missing_a_modality(dummy_valvular_df, tmp_path):
    dummy_valvular_df.loc[0, "ecg_embedding"] = None
    dummy_valvular_df.at[1, "echo_embedding"] = [float("nan")] * 1024
    path = tmp_path / "manifest.parquet"
    dummy_valvular_df.to_parquet(path, index=False)

    loaders = create_valvular_dataloaders(path, batch_size=4)

    assert len(loaders["train"].dataset) == 12


def test_dataset_refuses_manifest_without_embeddings(dummy_valvular_df):
    with pytest.raises(KeyError, match="echo_embedding"):
        ValvularMultimodalDataset(dummy_valvular_df.drop(columns=["echo_embedding"]))


def test_dataset_refuses_rows_missing_an_embedding(dummy_valvular_df):
    dummy_valvular_df.loc[0, "ecg_embedding"] = None
    with pytest.raises(ValueError, match="1 row"):
        ValvularMultimodalDataset(dummy_valvular_df, split="train")
    # the gap is in train, so the other splits still load
    assert len(ValvularMultimodalDataset(dummy_valvular_df, split="test")) == 4


def test_clip_level_echo_embeddings_are_padded_with_a_mask(dummy_valvular_df, tmp_path):
    rng = np.random.default_rng(0)
    clips = [rng.normal(0, 1, (1 + i % 3, 1024)).astype(np.float32) for i in range(20)]
    dummy_valvular_df["echo_embedding"] = [c.tolist() for c in clips]
    path = tmp_path / "clip_manifest.parquet"
    dummy_valvular_df.to_parquet(path, index=False)

    loaders = create_valvular_dataloaders(path, batch_size=4)

    # test rows are 16..19, with 2, 3, 1 and 2 clips: padded to 3, padding marked True
    batch = next(iter(loaders["test"]))
    assert batch.echo_emb.shape == (4, 3, 1024)
    assert batch.echo_mask.sum(dim=1).tolist() == [1, 0, 2, 1]
    np.testing.assert_allclose(batch.echo_emb[0, :2].numpy(), clips[16], rtol=1e-5)
    assert not batch.echo_emb[0, 2].any()


def _write_manifest_inputs(df, tmp_path):
    cohort_path = tmp_path / "cohort.parquet"
    echo_path = tmp_path / "echo.parquet"
    ecg_path = tmp_path / "ecg.parquet"
    df.drop(columns=["echo_embedding", "ecg_embedding"]).to_parquet(cohort_path, index=False)
    df[["subject_id", "echo_embedding"]].to_parquet(echo_path, index=False)
    df[["subject_id", "ecg_embedding"]].to_parquet(ecg_path, index=False)
    return cohort_path, echo_path, ecg_path


def test_build_valvular_manifest_runner(dummy_valvular_df, tmp_path):
    cohort_path, echo_path, ecg_path = _write_manifest_inputs(dummy_valvular_df, tmp_path)
    out_manifest = tmp_path / "out_manifest.parquet"

    summary = build_valvular_manifest(
        cohort_path=cohort_path,
        echo_path=echo_path,
        ecg_path=ecg_path,
        out_manifest=out_manifest,
        out_meta_csv=tmp_path / "out_meta.csv",
        out_summary_json=tmp_path / "out_summary.json",
    )

    assert summary["n_rows"] == 20
    built = pd.read_parquet(out_manifest)
    expected = dummy_valvular_df.set_index("subject_id")["echo_embedding"]
    for _, row in built.iterrows():
        np.testing.assert_allclose(row["echo_embedding"], expected[row["subject_id"]])


def test_build_valvular_manifest_needs_real_embeddings(dummy_valvular_df, tmp_path):
    cohort_path, echo_path, _ = _write_manifest_inputs(dummy_valvular_df, tmp_path)
    out_manifest = tmp_path / "out_manifest.parquet"

    with pytest.raises(FileNotFoundError, match="HuBERT-ECG"):
        build_valvular_manifest(
            cohort_path=cohort_path,
            echo_path=echo_path,
            ecg_path=tmp_path / "nope.parquet",
            out_manifest=out_manifest,
            out_meta_csv=tmp_path / "out_meta.csv",
            out_summary_json=tmp_path / "out_summary.json",
        )
    assert not out_manifest.exists()
