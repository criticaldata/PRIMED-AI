"""Cross-attention fused LVEF probe with missing-modality masking (M09).

Optional modality-dropout training (M13, #103): with ``modality_dropout=p`` each training
sample loses its echo branch with probability ``p`` and its ECG branch with probability
``p``, never both, with ``0 <= p < 0.5`` so complete pairs always remain in training. With
``null_tokens=True`` (which requires ``p > 0``, since a token is only trained when a branch
is dropped) a dropped branch is replaced by a learned per-branch token instead of zeros,
both in training and in the masked evaluation conditions. A dropout-trained run selects its
checkpoint on the mean validation MAE over the full and both masked conditions. The
defaults (``p=0``, no null token) leave training, selection and inference exactly as they
were, so existing checkpoints and results are unaffected.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from primed_ai.probes import manifest
from primed_ai.probes.common import (
    TokenEmbeddingDataset,
    auroc,
    collate_tokens,
    drop_non_finite,
    git_sha,
    read_table,
    regression_metrics,
    save_results,
)
from primed_ai.probes.concat_mlp import _ensure_ecg_tokens
from primed_ai.probes.echo_only import _ensure_tokens
from primed_ai.probes.layers import CrossAttentionFusion, MLPHead

ModalityMask = Literal["full", "echo_dropped", "ecg_dropped"]
MISSING_MODALITY_CONDITIONS: tuple[ModalityMask, ...] = (
    "full",
    "echo_dropped",
    "ecg_dropped",
)


BranchMask = bool | torch.Tensor
# Exclusive upper bound on the per-branch dropout rate. At 0.5 every training sample would
# be missing a branch ("never both" with equal rates), so no complete pair would be seen.
MAX_MODALITY_DROPOUT = 0.5
SELECTION_RULES = ("full", "combined")
NULL_TOKEN_KEYS = ("echo_null", "ecg_null")


class CrossAttnFusedProbe(nn.Module):
    """Cross-attention fusion + regression head.

    ``mask_echo`` / ``mask_ecg`` take a bool (whole batch) or a ``[B]`` bool tensor
    (per sample, used by modality-dropout training). With ``null_tokens=False`` and bool
    masks the forward pass is the original M09 one: the masked branch is zeroed inside
    the fusion layer. With ``null_tokens=True`` a masked branch is replaced by a learned
    ``[embed_dim]`` token, initialised at zero so training starts from the zero mask.
    """

    def __init__(
        self,
        embed_dim: int,
        hidden: int = 256,
        *,
        echo_dim: int | None = None,
        ecg_dim: int | None = None,
        null_tokens: bool = False,
    ) -> None:
        super().__init__()
        echo_dim = echo_dim or embed_dim
        ecg_dim = ecg_dim or embed_dim
        self.echo_proj = nn.Identity() if echo_dim == embed_dim else nn.Linear(echo_dim, embed_dim)
        self.ecg_proj = nn.Identity() if ecg_dim == embed_dim else nn.Linear(ecg_dim, embed_dim)
        self.fusion = CrossAttentionFusion(embed_dim)
        self.head = MLPHead(embed_dim * 2, hidden=hidden)
        self.null_tokens = null_tokens
        if null_tokens:
            # Registered after the existing layers and zero-initialised, so they draw
            # nothing from the RNG and every other weight initialises exactly as before.
            self.echo_null = nn.Parameter(torch.zeros(embed_dim))
            self.ecg_null = nn.Parameter(torch.zeros(embed_dim))
        else:
            self.echo_null = None
            self.ecg_null = None

    @classmethod
    def from_state_dict(
        cls,
        state: dict,
        embed_dim: int,
        hidden: int = 256,
        *,
        echo_dim: int | None = None,
        ecg_dim: int | None = None,
    ) -> CrossAttnFusedProbe:
        """Build the probe a checkpoint was trained as, and load it.

        Whether the checkpoint carries learned null tokens is read off its keys, so every
        evaluation path that loads through here masks a dropped branch the way the model
        was trained to see it: zeros for an M09 checkpoint, the null token for an M13 one.
        """
        present = [k in state for k in NULL_TOKEN_KEYS]
        if any(present) and not all(present):
            raise ValueError("checkpoint carries only one of the two null tokens")
        model = cls(
            embed_dim,
            hidden=hidden,
            echo_dim=echo_dim,
            ecg_dim=ecg_dim,
            null_tokens=all(present),
        )
        model.load_state_dict(state)
        return model

    @staticmethod
    def _substitute(
        tokens: torch.Tensor, mask: BranchMask, null: torch.Tensor | None
    ) -> torch.Tensor:
        if isinstance(mask, bool):
            if not mask:
                return tokens
            mask = torch.ones(tokens.size(0), dtype=torch.bool, device=tokens.device)
        mask = mask.to(device=tokens.device, dtype=torch.bool).view(-1, 1, 1)
        fill = torch.zeros_like(tokens) if null is None else null.expand_as(tokens)
        return torch.where(mask, fill, tokens)

    def forward(
        self,
        echo_tokens: torch.Tensor,
        ecg_tokens: torch.Tensor,
        *,
        mask_echo: BranchMask = False,
        mask_ecg: BranchMask = False,
        echo_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        echo_tokens = self.echo_proj(echo_tokens)
        ecg_tokens = self.ecg_proj(ecg_tokens)
        if not self.null_tokens and isinstance(mask_echo, bool) and isinstance(mask_ecg, bool):
            # M09 path, kept verbatim so existing checkpoints score byte-identically.
            fused = self.fusion(
                echo_tokens,
                ecg_tokens,
                mask_echo=mask_echo,
                mask_ecg=mask_ecg,
                echo_mask=echo_mask,
            )
        else:
            fused = self.fusion(
                self._substitute(echo_tokens, mask_echo, self.echo_null),
                self._substitute(ecg_tokens, mask_ecg, self.ecg_null),
                echo_mask=echo_mask,
            )
        return self.head(fused)


def check_modality_dropout(p: float) -> None:
    """Reject a per-branch dropout rate outside ``[0, 0.5)``."""
    if not 0.0 <= p < MAX_MODALITY_DROPOUT:
        raise ValueError(
            f"modality dropout must be in [0, {MAX_MODALITY_DROPOUT:g}), got {p}: at "
            f"{MAX_MODALITY_DROPOUT:g} no training sample keeps both branches"
        )


def sample_branch_drops(
    batch_size: int, p: float, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample ``(drop_echo, drop_ecg)`` masks for modality-dropout training.

    One uniform draw per sample: ``u < p`` drops echo, ``p <= u < 2p`` drops ECG. Each
    branch is dropped with probability exactly ``p`` and never both, and a sample stays
    complete with probability ``1 - 2p``. ``p`` must be below 0.5 so that complete pairs
    remain in training.
    """
    check_modality_dropout(p)
    u = torch.rand(batch_size, generator=generator)
    return u < p, (u >= p) & (u < 2 * p)


def _train_epoch(
    model,
    loader,
    optim,
    device,
    *,
    modality_dropout: float = 0.0,
    generator: torch.Generator | None = None,
) -> None:
    model.train()
    loss_fn = nn.MSELoss()
    for batch in loader:
        echo = batch["echo"].to(device)
        ecg = batch["ecg"].to(device)
        y = batch["lvef"].to(device)
        optim.zero_grad()
        if modality_dropout > 0:
            # Own generator: the global RNG stream (shuffling, nn.Dropout) is consumed in
            # the same order as a p=0 run, so the only difference is the dropped branches.
            drop_echo, drop_ecg = sample_branch_drops(y.size(0), modality_dropout, generator)
            pred = model(
                echo,
                ecg,
                mask_echo=drop_echo.to(device),
                mask_ecg=drop_ecg.to(device),
                echo_mask=batch["echo_mask"].to(device),
            )
        else:
            pred = model(echo, ecg, echo_mask=batch["echo_mask"].to(device))
        loss = loss_fn(pred, y)
        loss.backward()
        optim.step()


@torch.no_grad()
def _condition_arrays(
    model: CrossAttnFusedProbe,
    loader: DataLoader,
    device: str,
    condition: ModalityMask,
) -> dict:
    model.eval()
    mask_echo = condition == "echo_dropped"
    mask_ecg = condition == "ecg_dropped"
    ys, preds, ef = [], [], []
    for batch in loader:
        pred = (
            model(
                batch["echo"].to(device),
                batch["ecg"].to(device),
                mask_echo=mask_echo,
                mask_ecg=mask_ecg,
                echo_mask=batch["echo_mask"].to(device),
            )
            .cpu()
            .numpy()
        )
        ys.append(batch["lvef"].numpy())
        preds.append(pred)
        ef.append(batch["ef_le_40"].numpy())
    y = np.concatenate(ys)
    p = np.concatenate(preds)
    ef = np.concatenate(ef).astype(bool)
    return {"lvef": y, "prediction": p, "ef_le_40": ef}


def _metrics_from_arrays(arrays: dict) -> dict:
    metrics = regression_metrics(arrays["lvef"], arrays["prediction"])
    metrics["ef40_auroc"] = round(auroc(arrays["ef_le_40"], -arrays["prediction"]), 4)
    return metrics


@torch.no_grad()
def _eval_condition(
    model: CrossAttnFusedProbe,
    loader: DataLoader,
    device: str,
    condition: ModalityMask,
) -> dict:
    return _metrics_from_arrays(_condition_arrays(model, loader, device, condition))


def prepare_fused_probe_data(
    cohort_path, echo_embedding_path=None, ecg_embedding_path=None
) -> tuple[dict[str, pd.DataFrame], int]:
    """Load paired cohort + cached embeddings; return train/val/test frames and the
    number of rows dropped for holding non-finite values.

    With both embedding paths omitted, ``cohort_path`` is read as a joined manifest
    that already carries ``echo_embedding``/``ecg_embedding`` inline.
    """
    if echo_embedding_path is None and ecg_embedding_path is None:
        df = manifest.load(cohort_path)
    elif echo_embedding_path is None or ecg_embedding_path is None:
        raise ValueError(
            "pass both embedding paths for the two-table layout, or neither to read "
            "cohort_path as a joined manifest"
        )
    else:
        coh = read_table(cohort_path)
        echo_emb = read_table(echo_embedding_path)
        ecg_emb = read_table(ecg_embedding_path)
        echo_key = "echo_study_id" if "echo_study_id" in coh.columns else "subject_id"
        ecg_key = "ecg_record_id"
        if echo_key not in echo_emb.columns:
            echo_emb = echo_emb.rename(columns={echo_emb.columns[0]: echo_key})
        if ecg_key not in ecg_emb.columns:
            if "ecg_study_id" in ecg_emb.columns:
                ecg_emb = ecg_emb.rename(columns={"ecg_study_id": ecg_key})
            else:
                ecg_emb = ecg_emb.rename(columns={ecg_emb.columns[0]: ecg_key})

        df = coh.merge(echo_emb, on=echo_key, how="inner").merge(ecg_emb, on=ecg_key, how="inner")
    df = _ensure_tokens(df)
    df = _ensure_ecg_tokens(df)
    df, n_dropped = drop_non_finite(df, ("echo_tokens", "ecg_tokens"))
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if min(len(parts[s]) for s in parts) == 0:
        raise ValueError("train/val/test must all be non-empty")
    return parts, n_dropped


def fused_probe_loader(
    frame: pd.DataFrame,
    *,
    embed_dim: int,
    batch_size: int,
    shuffle: bool = False,
) -> DataLoader:
    ds = TokenEmbeddingDataset(frame, ecg_col="ecg_tokens")
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_tokens(b, pad_dim=embed_dim),
    )


def evaluate_missing_modality(
    model: CrossAttnFusedProbe,
    loader: DataLoader,
    device: str,
) -> dict[ModalityMask, dict]:
    """Evaluate one fused checkpoint under full and inference-time dropped inputs."""
    return {
        condition: _eval_condition(model, loader, device, condition)
        for condition in MISSING_MODALITY_CONDITIONS
    }


def predict_missing_modality(
    model: CrossAttnFusedProbe,
    loader: DataLoader,
    device: str,
) -> dict[ModalityMask, dict]:
    """Collect labels and predictions for each missing-modality condition."""
    return {
        condition: _condition_arrays(model, loader, device, condition)
        for condition in MISSING_MODALITY_CONDITIONS
    }


def run(
    cohort_path,
    echo_embedding_path=None,
    ecg_embedding_path=None,
    out_dir="probes/fused",
    *,
    embed_dim: int = 16,
    echo_dim: int | None = None,
    ecg_dim: int | None = None,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
    modality_dropout: float = 0.0,
    null_tokens: bool = False,
    selection: str | None = None,
) -> dict:
    """Train the fused probe and keep the epoch with the best validation score.

    ``modality_dropout`` and ``null_tokens`` switch on M13 training (see the module
    docstring). ``selection`` picks the validation score: ``"full"`` is full-input MAE (the
    M09 rule), ``"combined"`` is the mean MAE over full, echo-dropped and ECG-dropped. The
    default is ``"full"`` without dropout and ``"combined"`` with it, so a model trained for
    missing inputs is also selected on them, and M09 training is unchanged.
    """
    check_modality_dropout(modality_dropout)
    if null_tokens and modality_dropout == 0:
        raise ValueError(
            "null_tokens needs modality_dropout > 0: with no branch dropped in training the "
            "tokens get no gradient and stay at their zero initialisation"
        )
    if selection is None:
        selection = "combined" if modality_dropout > 0 else "full"
    if selection not in SELECTION_RULES:
        raise ValueError(f"selection must be one of {SELECTION_RULES}, got {selection!r}")
    conditions = ("full",) if selection == "full" else MISSING_MODALITY_CONDITIONS
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    echo_dim = echo_dim or embed_dim
    ecg_dim = ecg_dim or embed_dim

    parts, n_dropped = prepare_fused_probe_data(
        cohort_path, echo_embedding_path, ecg_embedding_path
    )

    model = CrossAttnFusedProbe(
        embed_dim, echo_dim=echo_dim, ecg_dim=ecg_dim, null_tokens=null_tokens
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    drop_gen = torch.Generator().manual_seed(seed) if modality_dropout > 0 else None
    best_val = float("inf")
    best_state = None
    for _ in range(epochs):
        _train_epoch(
            model,
            fused_probe_loader(
                parts["train"], embed_dim=echo_dim, batch_size=batch_size, shuffle=True
            ),
            optim,
            device,
            modality_dropout=modality_dropout,
            generator=drop_gen,
        )
        val_loader = fused_probe_loader(parts["val"], embed_dim=echo_dim, batch_size=batch_size)
        val_mae = sum(
            _eval_condition(model, val_loader, device, condition)["mae"] for condition in conditions
        ) / len(conditions)
        if val_mae < best_val:
            best_val = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), out / "cross_attn_fused.pt")

    val_loader = fused_probe_loader(parts["val"], embed_dim=echo_dim, batch_size=batch_size)
    test_loader = fused_probe_loader(parts["test"], embed_dim=echo_dim, batch_size=batch_size)
    results = {
        "task": "M09_cross_attn_fused_probe",
        "issue": 27,
        "seed": seed,
        "git_sha": git_sha(),
        "fusion_dim": embed_dim,
        "echo_dim": echo_dim,
        "n_dropped_nonfinite": n_dropped,
        "ecg_dim": ecg_dim,
        "n": {k: len(v) for k, v in parts.items()},
        "val": evaluate_missing_modality(model, val_loader, device),
        "test": evaluate_missing_modality(model, test_loader, device),
        "supports_missing_modality_inference": True,
        "modality_dropout": modality_dropout,
        "null_tokens": null_tokens,
        "checkpoint_selection": selection,
    }
    save_results(out / "results.json", results)
    return results
