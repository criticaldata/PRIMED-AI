"""Train and Evaluate Neural Multi-Modal Probes (Cross-Attention & Concat-MLP) for Task B.

Features:
  - Multi-task training for Aortic Stenosis (AS), Mitral Regurgitation (MR), and Tricuspid Regurgitation (TR).
  - Missing-modality evaluation (Full vs. Drop-Echo vs. Drop-ECG).
  - Modality-Failure Analysis (MFA): Loud vs. Silent failure profiling on missed critical cases.
  - Writes metrics.json and a summary table.

Not done here: the demographic fairness audit and figures. For the linear probes
scripts/train_valvular_probes.py writes fairness_audit.json.

Usage:
  python scripts/train_valvular_neural_probes.py --model cross_attn --epochs 25
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import brier_score_loss

from primed_ai.data.valvular_dataset import ValvularBatch, create_valvular_dataloaders
from primed_ai.probes.neural_valvular import ConcatMLPValvularProbe, CrossAttentionValvularProbe
from primed_ai.probes.valvular import auprc_safe, auroc_safe, bootstrap_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train_valvular_neural_probes")

# How this script simulates a missing modality, written to metrics.json next to the linear
# script's "standardized space" entry so the two can be told apart from the results file.
NEURAL_MASKING = {
    "concat_mlp": "zeros in place of the pooled embedding (probe mask_echo / mask_ecg)",
    "cross_attn": "zeros in place of the projected tokens (probe mask_echo / mask_ecg)",
}

TARGET_KEYS = [
    ("as_logits", "as_moderate_or_severe", "Aortic Stenosis (Mod/Sev)"),
    ("mr_logits", "mr_moderate_or_severe", "Mitral Regurgitation (Mod/Sev)"),
    ("tr_logits", "tr_moderate_or_severe", "Tricuspid Regurgitation (Mod/Sev)"),
]


def model_inputs(batch: ValvularBatch, device: torch.device) -> tuple:
    """(echo, ecg, echo_mask) on ``device``.

    The dataset refuses a row without an embedding, so every row here has both. A missing
    modality is simulated on top of that, with the model's ``mask_echo`` / ``mask_ecg``.
    """
    echo_mask = None if batch.echo_mask is None else batch.echo_mask.to(device)
    return batch.echo_emb.to(device), batch.ecg_emb.to(device), echo_mask


def selection_score(metrics: dict) -> float:
    """Mean validation AUROC over the targets where it is defined.

    np.mean returns NaN as soon as one target is single-class in validation; NaN never
    beats the best score, so no checkpoint was written and the run died on torch.load.
    """
    aurocs = np.array([metrics[t]["auroc"] for _, t, _ in TARGET_KEYS], dtype=float)
    if np.isnan(aurocs).all():
        raise SystemExit(
            "no validation target has both classes among its labelled rows; "
            "there is nothing to select a checkpoint on"
        )
    return float(np.nanmean(aurocs))


def compute_multitask_loss(
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    grades: torch.Tensor,
    bce_loss_fn: nn.BCEWithLogitsLoss,
    ce_loss_fn: nn.CrossEntropyLoss,
    grade_weight: float = 0.3,
    label_known: torch.Tensor | None = None,
) -> torch.Tensor:
    known_all = torch.ones_like(labels, dtype=torch.bool) if label_known is None else label_known

    # Binary gate losses, over the rows that have a label for that gate. Each target's loss
    # is a mean over its own labelled rows, so a target with two labelled rows in a batch
    # weighs as much as one with sixty-four.
    total_gate_loss = outputs["as_logits"].sum() * 0.0
    for i, (logit_key, _, _) in enumerate(TARGET_KEYS):
        known = known_all[:, i]
        if known.any():
            total_gate_loss = total_gate_loss + bce_loss_fn(
                outputs[logit_key][known], labels[known, i]
            )

    # Ordinal grade losses, over the rows that have a grade (-1 = none) and a label for that
    # valve. A grade on a study with no label would train the grade head on a row the gate
    # head is told to ignore; with the note-based grades a 0 can mean "not mentioned".
    grade_losses = []
    for i, grade_key in enumerate(["as_grade_logits", "mr_grade_logits", "tr_grade_logits"]):
        target_g = grades[:, i].long()
        valid_mask = (target_g >= 0) & known_all[:, i]
        if valid_mask.any():
            grade_losses.append(ce_loss_fn(outputs[grade_key][valid_mask], target_g[valid_mask]))

    total_grade_loss = (
        sum(grade_losses) if grade_losses else torch.tensor(0.0, device=labels.device)
    )
    return total_gate_loss + grade_weight * total_grade_loss


@torch.no_grad()
def evaluate_model_on_split(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    mask_modality: str | None = None,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> dict:
    """Score one split. ``n_bootstrap=0`` skips the interval, as epoch selection needs none."""
    model.eval()
    mask_echo = mask_modality == "echo"
    mask_ecg = mask_modality == "ecg"

    all_probs = {logit_key: [] for logit_key, _, _ in TARGET_KEYS}
    all_labels, all_known, all_subjects = [], [], []

    for batch in loader:
        echo, ecg, echo_mask = model_inputs(batch, device)
        out = model(echo, ecg, mask_echo=mask_echo, mask_ecg=mask_ecg, echo_mask=echo_mask)

        for logit_key in all_probs:
            all_probs[logit_key].append(torch.sigmoid(out[logit_key]).cpu().numpy())
        all_labels.append(batch.labels.numpy())
        all_known.append(batch.label_known.numpy())
        all_subjects.append(batch.subject_id.numpy())

    labels = np.concatenate(all_labels)
    label_known = np.concatenate(all_known)
    subject_ids = np.concatenate(all_subjects)
    probs_dict = {
        target_name: np.concatenate(all_probs[logit_key])
        for logit_key, target_name, _ in TARGET_KEYS
    }

    metrics = {}
    for i, (_, target_name, display_name) in enumerate(TARGET_KEYS):
        known = label_known[:, i]
        y = labels[known, i].astype(bool)
        p = probs_dict[target_name][known]

        metrics[target_name] = {
            "display_name": display_name,
            "n": int(known.sum()),
            "n_missing_label": int((~known).sum()),
            "auroc": round(auroc_safe(y, p), 4),
            "auprc": round(auprc_safe(y, p), 4),
            "brier_score": round(float(brier_score_loss(y, p)), 4) if len(y) else float("nan"),
            "prevalence": round(float(y.mean()), 4) if len(y) else float("nan"),
        }
        if n_bootstrap > 0:
            # patients, not studies, are resampled: a patient's studies are not independent
            boot = bootstrap_ci(
                y, p, auroc_safe, n_bootstrap=n_bootstrap, seed=seed, groups=subject_ids[known]
            )
            metrics[target_name].update(
                auroc_ci95=boot["ci95"],
                n_bootstrap=boot["n_bootstrap"],
                resampling_unit=boot["resampling_unit"],
                n_patients=boot["n_patients"],
                n_auroc_replicates=boot["n_replicates"],
                n_auroc_discarded=boot["n_discarded"],
            )

    return {
        "metrics": metrics,
        "probs": probs_dict,
        "labels": labels,
        "label_known": label_known,
        "subject_ids": subject_ids,
    }


def compute_mfa_dropout_report(full_eval: dict, drop_echo_eval: dict) -> dict:
    report = {}
    for i, (_, target_name, display_name) in enumerate(TARGET_KEYS):
        known = full_eval["label_known"][:, i]
        y_true = full_eval["labels"][known, i].astype(bool)
        p_full = full_eval["probs"][target_name][known]
        p_drop = drop_echo_eval["probs"][target_name][known]

        was_correct = (p_full >= 0.5) == y_true
        now_wrong = (p_drop >= 0.5) != y_true
        induced_critical = was_correct & now_wrong & y_true

        silent_miss = induced_critical & (p_drop < 0.35)
        loud_miss = induced_critical & (p_drop >= 0.35)

        n_induced = int(induced_critical.sum())
        n_silent = int(silent_miss.sum())
        n_loud = int(loud_miss.sum())

        report[target_name] = {
            "display_name": display_name,
            "test_positive_cases": int(y_true.sum()),
            "induced_critical_misses_on_echo_drop": n_induced,
            "silent_misses": n_silent,
            "loud_misses": n_loud,
            "silent_miss_rate": round(float(n_silent / max(1, n_induced)), 4),
        }
    return report


def main():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=str(repo_root / "data" / "processed" / "valvular_echo_hubert_manifest.parquet"),
    )
    parser.add_argument("--out-dir", default=str(repo_root / "results" / "valvular_neural"))
    parser.add_argument("--model", choices=["cross_attn", "concat_mlp"], default="cross_attn")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="bootstrap replicates for the test-split AUROC intervals",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Creating Task B Valvular Multimodal DataLoaders...")
    loaders = create_valvular_dataloaders(args.manifest, batch_size=args.batch_size)

    log.info("Instantiating %s model architecture...", args.model)
    if args.model == "cross_attn":
        model = CrossAttentionValvularProbe(embed_dim=256, echo_dim=1024, ecg_dim=768).to(device)
    else:
        model = ConcatMLPValvularProbe(echo_dim=1024, ecg_dim=768, hidden_dim=256).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    bce_loss = nn.BCEWithLogitsLoss()
    ce_loss = nn.CrossEntropyLoss()

    log.info("Starting Multi-Task Neural Probe Training (%d epochs)...", args.epochs)
    best_val_auc = -1.0
    best_checkpoint_path = out_dir / f"valvular_{args.model}.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in loaders["train"]:
            echo, ecg, echo_mask = model_inputs(batch, device)
            labels = batch.labels.to(device)
            grades = batch.grades.to(device)

            optimizer.zero_grad()
            out = model(echo, ecg, echo_mask=echo_mask)
            loss = compute_multitask_loss(
                out,
                labels,
                grades,
                bce_loss,
                ce_loss,
                label_known=batch.label_known.to(device),
            )
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch.labels)

        scheduler.step()
        train_loss /= len(loaders["train"].dataset)

        # Validation evaluation: point estimates only, no bootstrap per epoch
        val_eval = evaluate_model_on_split(model, loaders["val"], device)
        mean_val_auc = selection_score(val_eval["metrics"])

        if mean_val_auc > best_val_auc:
            best_val_auc = mean_val_auc
            torch.save(model.state_dict(), best_checkpoint_path)

        if epoch % 5 == 0 or epoch == args.epochs:
            log.info(
                "Epoch %2d/%2d | Train Loss: %.4f | Val Mean AUROC: %.4f",
                epoch,
                args.epochs,
                train_loss,
                mean_val_auc,
            )

    log.info("Loading best checkpoint (Val Mean AUROC: %.4f) for test evaluation...", best_val_auc)
    model.load_state_dict(torch.load(best_checkpoint_path, weights_only=True))

    log.info(
        "Running Missing-Modality Evaluation on Held-out Test Split (n=%d)...",
        len(loaders["test"].dataset),
    )
    test_kwargs = {"n_bootstrap": args.n_bootstrap, "seed": args.seed}
    full_eval = evaluate_model_on_split(model, loaders["test"], device, **test_kwargs)
    drop_echo_eval = evaluate_model_on_split(
        model, loaders["test"], device, mask_modality="echo", **test_kwargs
    )
    drop_ecg_eval = evaluate_model_on_split(
        model, loaders["test"], device, mask_modality="ecg", **test_kwargs
    )

    # Modality Failure Analysis
    mfa_report = compute_mfa_dropout_report(full_eval, drop_echo_eval)

    # Summary table
    table_rows = []
    for _, target_name, display_name in TARGET_KEYS:
        f_res = full_eval["metrics"][target_name]
        d_ecg = drop_ecg_eval["metrics"][target_name]
        d_echo = drop_echo_eval["metrics"][target_name]

        table_rows.append(
            {
                "Target": display_name,
                "Full (Echo+ECG) AUROC": f"{f_res['auroc']:.3f}"
                + (
                    f" [{f_res['auroc_ci95'][0]:.3f}, {f_res['auroc_ci95'][1]:.3f}]"
                    if "auroc_ci95" in f_res
                    else ""
                ),
                "Drop-ECG (Echo Only) AUROC": f"{d_ecg['auroc']:.3f}",
                "Drop-Echo (ECG Only) AUROC": f"{d_echo['auroc']:.3f}",
            }
        )

    summary_df = pd.DataFrame(table_rows)
    summary_df.to_csv(out_dir / "valvular_neural_results_table.csv", index=False)

    results_payload = {
        "architecture": args.model,
        "n_train": len(loaders["train"].dataset),
        "n_val": len(loaders["val"].dataset),
        "n_test": len(loaders["test"].dataset),
        "n_test_patients": int(np.unique(full_eval["subject_ids"]).size),
        "bootstrap_resampling_unit": "patient",
        "missing_modality_masking": NEURAL_MASKING[args.model],
        "full_multimodal": full_eval["metrics"],
        "drop_ecg": drop_ecg_eval["metrics"],
        "drop_echo": drop_echo_eval["metrics"],
        "mfa_dropout_report": mfa_report,
    }

    with (out_dir / "metrics.json").open("w") as f:
        json.dump(results_payload, f, indent=2)

    print("\n" + "=" * 75)
    print(
        f"TASK B NEURAL PROBE RESULTS ({args.model.upper()}) ON TEST SET (n={len(loaders['test'].dataset)})"
    )
    print("=" * 75)
    print(summary_df.to_string(index=False))
    print("=" * 75)
    print("\nLOUD VS. SILENT MISSING-MODALITY DROPOUT PROFILE (Echo Dropped):")
    for t, rep in mfa_report.items():
        print(
            f"  - {rep['display_name']:32s}: Induced Misses = {rep['induced_critical_misses_on_echo_drop']:2d} | Silent = {rep['silent_misses']:2d} ({rep['silent_miss_rate'] * 100:.1f}%) | Loud = {rep['loud_misses']:2d}"
        )
    print("=" * 75)


if __name__ == "__main__":
    main()
