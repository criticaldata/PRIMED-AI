"""PyTorch Dataset & DataLoader for Task B Valvular Hemodynamic Disease.

Loads synchronized EchoJEPA and HuBERT-ECG embeddings alongside multi-task
valvular disease labels (Aortic Stenosis, Mitral Regurgitation, Tricuspid Regurgitation).

Supports:
  - Subject-level split isolation (train/val/test)
  - Missing-modality simulation (mask_echo, mask_ecg)
  - Multi-task binary gates and ordinal severity grades
  - Demographic metadata preservation for fairness audits
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

log = logging.getLogger(__name__)

VALVULAR_TARGETS = [
    "as_moderate_or_severe",
    "mr_moderate_or_severe",
    "tr_moderate_or_severe",
]

VALVULAR_GRADES = [
    "as_grade",
    "mr_grade",
    "tr_grade",
]


def _vector(v) -> np.ndarray | None:
    """One float32 study vector, or None when the cell holds nothing usable.

    A clip-level ``(n_clips, dim)`` cell is mean-pooled: nothing downstream of this loader
    takes a clip mask, and pooled is what the Task A probes settled on (E12).
    """
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    arr = np.asarray(v)
    if arr.size == 0:
        return None
    if arr.dtype == object:
        # parquet hands list<list<float>> back as an array of per-clip arrays
        arr = np.stack(arr)
    arr = arr.astype(np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0)
    return arr if arr.ndim == 1 and np.isfinite(arr).all() else None


def paired_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a finite embedding in both modalities, parsed to study-level vectors.

    KeyError if an embedding column is absent.
    """
    cols = ("echo_embedding", "ecg_embedding")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        # a label-only cohort used to load as all-zero inputs and train without complaint
        raise KeyError(
            f"{missing} not in the manifest; build it with scripts/build_valvular_manifest.py"
        )
    df = df.copy()
    for c in cols:
        df[c] = [_vector(v) for v in df[c]]
    keep = df[cols[0]].notna() & df[cols[1]].notna()
    if not keep.all():
        log.warning("dropping %d of %d rows without both embeddings", (~keep).sum(), len(df))
    return df[keep].reset_index(drop=True)


@dataclass
class ValvularBatch:
    subject_id: torch.Tensor
    echo_emb: torch.Tensor  # (B, 1024) or (B, N_clips, 1024)
    ecg_emb: torch.Tensor  # (B, 768)
    labels: torch.Tensor  # (B, 3) binary targets [AS, MR, TR]
    grades: torch.Tensor  # (B, 3) ordinal severity grades [0..3]
    has_echo: torch.Tensor  # (B,) boolean mask
    has_ecg: torch.Tensor  # (B,) boolean mask
    demographics: dict[str, list]


class ValvularMultimodalDataset(Dataset):
    """Dataset for multimodal Task B valvular hemodynamic disease evaluation."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        split: str | None = None,
        mask_modality: str | None = None,  # 'echo', 'ecg', or None
    ):
        if split is not None:
            manifest_df = manifest_df[manifest_df["split"] == split]
        self.df = paired_rows(manifest_df)
        if len(self.df) != len(manifest_df):
            # a missing embedding used to be zero-filled here, which the probes cannot tell
            # apart from a real input; masking is the only place a zero vector is legitimate
            raise ValueError(
                f"{len(manifest_df) - len(self.df)} row(s) lack a usable echo or ECG embedding; "
                "drop them with paired_rows() before building the dataset"
            )
        self.mask_modality = mask_modality

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        echo_vec, ecg_vec = row["echo_embedding"], row["ecg_embedding"]
        has_echo = has_ecg = True

        # Apply runtime missing modality dropout
        if self.mask_modality == "echo":
            echo_vec = np.zeros_like(echo_vec)
            has_echo = False
        elif self.mask_modality == "ecg":
            ecg_vec = np.zeros_like(ecg_vec)
            has_ecg = False

        # Multi-task binary labels
        labels = np.array(
            [
                float(bool(row.get("as_moderate_or_severe", False))),
                float(bool(row.get("mr_moderate_or_severe", False))),
                float(bool(row.get("tr_moderate_or_severe", False))),
            ],
            dtype=np.float32,
        )

        # Multi-task ordinal grades (-1 if unassigned)
        grades = np.array(
            [
                float(row.get("as_grade", -1) if pd.notna(row.get("as_grade")) else -1),
                float(row.get("mr_grade", -1) if pd.notna(row.get("mr_grade")) else -1),
                float(row.get("tr_grade", -1) if pd.notna(row.get("tr_grade")) else -1),
            ],
            dtype=np.float32,
        )

        return {
            "subject_id": int(row.get("subject_id", 0)),
            "echo_emb": torch.from_numpy(echo_vec),
            "ecg_emb": torch.from_numpy(ecg_vec),
            "labels": torch.from_numpy(labels),
            "grades": torch.from_numpy(grades),
            "has_echo": has_echo,
            "has_ecg": has_ecg,
            "sex": str(row.get("sex", "UNKNOWN")),
            "age": float(row.get("age", 0)) if pd.notna(row.get("age")) else 0.0,
            "race": str(row.get("race", "UNKNOWN")),
        }


def collate_valvular_batch(items: Sequence[dict]) -> ValvularBatch:
    subject_ids = torch.tensor([item["subject_id"] for item in items], dtype=torch.int64)
    echo_embs = torch.stack([item["echo_emb"] for item in items], dim=0)
    ecg_embs = torch.stack([item["ecg_emb"] for item in items], dim=0)
    labels = torch.stack([item["labels"] for item in items], dim=0)
    grades = torch.stack([item["grades"] for item in items], dim=0)
    has_echo = torch.tensor([item["has_echo"] for item in items], dtype=torch.bool)
    has_ecg = torch.tensor([item["has_ecg"] for item in items], dtype=torch.bool)

    demographics = {
        "sex": [item["sex"] for item in items],
        "age": [item["age"] for item in items],
        "race": [item["race"] for item in items],
    }

    return ValvularBatch(
        subject_id=subject_ids,
        echo_emb=echo_embs,
        ecg_emb=ecg_embs,
        labels=labels,
        grades=grades,
        has_echo=has_echo,
        has_ecg=has_ecg,
        demographics=demographics,
    )


def create_valvular_dataloaders(
    manifest_path: str | Path,
    batch_size: int = 64,
    num_workers: int = 0,
    mask_modality_eval: str | None = None,
) -> dict[str, DataLoader]:
    df = (
        pd.read_parquet(manifest_path)
        if str(manifest_path).endswith(".parquet")
        else pd.read_csv(manifest_path)
    )
    # the probes take no availability mask, so a row missing a modality can't be trained on
    df = paired_rows(df)

    train_ds = ValvularMultimodalDataset(df, split="train")
    val_ds = ValvularMultimodalDataset(df, split="val", mask_modality=mask_modality_eval)
    test_ds = ValvularMultimodalDataset(df, split="test", mask_modality=mask_modality_eval)

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_valvular_batch,
            num_workers=num_workers,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_valvular_batch,
            num_workers=num_workers,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_valvular_batch,
            num_workers=num_workers,
        ),
    }
