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

from primed_ai.probes.valvular import label_arrays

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


def embedding_array(value) -> np.ndarray:
    """Float32 array for one manifest cell: ``(D,)`` per study or ``(N_clips, D)`` per clip.

    pyarrow hands a ``list<list<float>>`` cell back as an object array of per-clip arrays,
    which ``np.asarray(..., dtype=float32)`` refuses.
    """
    if isinstance(value, np.ndarray) and value.dtype == object:
        return np.stack([np.asarray(clip, dtype=np.float32) for clip in value])
    # a copy: parquet cells come back read-only and torch.from_numpy shares memory
    return np.array(value, dtype=np.float32)


def paired_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a finite embedding in both modalities; KeyError if a column is absent.

    Cells are returned as stored. A clip-level ``(N_clips, D)`` echo cell stays clip-level:
    the neural probes take it with a padding mask and the linear script mean-pools it.
    """
    cols = ("echo_embedding", "ecg_embedding")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        # a label-only cohort used to load as all-zero inputs and train without complaint
        raise KeyError(
            f"{missing} not in the manifest; build it with scripts/build_valvular_manifest.py"
        )

    def usable(v) -> bool:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return False
        arr = embedding_array(v)
        return arr.size > 0 and bool(np.isfinite(arr).all())

    keep = df[cols[0]].map(usable) & df[cols[1]].map(usable)
    if not keep.all():
        log.warning("dropping %d of %d rows without both embeddings", (~keep).sum(), len(df))
    return df[keep].reset_index(drop=True)


@dataclass
class ValvularBatch:
    subject_id: torch.Tensor
    echo_emb: torch.Tensor  # (B, 1024) or (B, N_clips, 1024), zero-padded to the batch max
    echo_mask: torch.Tensor | None  # (B, N_clips), True where padded; None for (B, 1024)
    ecg_emb: torch.Tensor  # (B, 768)
    labels: torch.Tensor  # (B, 3) binary targets [AS, MR, TR]; 0 where label_known is False
    label_known: torch.Tensor  # (B, 3) False where the study has no label for that target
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

        # subject_id used to default to 0 when absent, which makes every row one patient
        # once intervals resample patients; refuse instead of guessing
        if "subject_id" not in self.df.columns:
            raise KeyError("subject_id not in the manifest; patient-level intervals need it")
        if self.df["subject_id"].isna().any():
            raise ValueError(
                f"{int(self.df['subject_id'].isna().sum())} row(s) have no subject_id; "
                "every study needs its patient id"
            )

        absent = [t for t in VALVULAR_TARGETS if t not in self.df.columns]
        if absent:
            # row.get(target, False) used to read an absent column as all-negative
            raise KeyError(f"{absent} not in the manifest")
        pairs = [label_arrays(self.df[t]) for t in VALVULAR_TARGETS]
        self.labels = np.stack([y for y, _ in pairs], axis=1).astype(np.float32)
        self.label_known = np.stack([known for _, known in pairs], axis=1)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        # __init__ refused rows without an embedding, so the only zero vectors are the masked ones
        echo_vec = embedding_array(row["echo_embedding"])  # (D,) or (N_clips, D)
        ecg_vec = embedding_array(row["ecg_embedding"])
        has_echo = has_ecg = True

        # Apply runtime missing modality dropout
        if self.mask_modality == "echo":
            echo_vec = np.zeros_like(echo_vec)
            has_echo = False
        elif self.mask_modality == "ecg":
            ecg_vec = np.zeros_like(ecg_vec)
            has_ecg = False

        # Multi-task binary labels; a missing label is neither class (see label_known)
        labels = self.labels[idx]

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
            "subject_id": int(row["subject_id"]),
            "echo_emb": torch.from_numpy(echo_vec),
            "ecg_emb": torch.from_numpy(ecg_vec),
            "labels": torch.from_numpy(labels.copy()),
            "label_known": torch.from_numpy(self.label_known[idx].copy()),
            "grades": torch.from_numpy(grades),
            "has_echo": has_echo,
            "has_ecg": has_ecg,
            "sex": str(row.get("sex", "UNKNOWN")),
            # NaN, not 0: a missing age must not read as a newborn in an age-band audit
            "age": float(row["age"]) if pd.notna(row.get("age")) else float("nan"),
            "race": str(row.get("race", "UNKNOWN")),
        }


def collate_valvular_batch(items: Sequence[dict]) -> ValvularBatch:
    subject_ids = torch.tensor([item["subject_id"] for item in items], dtype=torch.int64)
    echo_items = [item["echo_emb"] for item in items]
    if all(e.ndim == 1 for e in echo_items):
        echo_embs, echo_mask = torch.stack(echo_items, dim=0), None
    else:
        # Studies carry different clip counts: pad to the batch max and hand the pad
        # positions on, True where padded, as probes.common.collate_tokens does for Task A.
        clips = [e.unsqueeze(0) if e.ndim == 1 else e for e in echo_items]
        lengths = torch.tensor([c.size(0) for c in clips])
        echo_embs = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True)
        echo_mask = torch.arange(echo_embs.size(1))[None, :] >= lengths[:, None]
    ecg_embs = torch.stack([item["ecg_emb"] for item in items], dim=0)
    labels = torch.stack([item["labels"] for item in items], dim=0)
    label_known = torch.stack([item["label_known"] for item in items], dim=0)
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
        echo_mask=echo_mask,
        ecg_emb=ecg_embs,
        labels=labels,
        label_known=label_known,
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
