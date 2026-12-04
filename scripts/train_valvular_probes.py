"""Train and Evaluate Multi-Target Valvular Probes (Task B) with MFA & Fairness Audits.

Trains ECG-only, Echo-only, and Multimodal Probes for:
  - Aortic Stenosis (AS Mod/Sev)
  - Mitral Regurgitation (MR Mod/Sev)
  - Tricuspid Regurgitation (TR Mod/Sev)

Runs:
  1. Train / Val / Test evaluation with 95% bootstrap confidence intervals.
  2. Missing-Modality Robustness analysis (Full vs. Drop-Echo vs. Drop-ECG).
  3. Loud vs. Silent Dropout Profiling on newly-missed critical cases.
  4. Fairness stratification across Sex, Age Band, and Race.

Outputs:
  - results/valvular/metrics.json
  - results/valvular/fairness_audit.json
  - results/valvular/mfa_dropout_report.json
  - results/valvular/valvular_summary_table.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump

from primed_ai.data.valvular_dataset import embedding_array, paired_rows
from primed_ai.probes.valvular import (
    VALVULAR_TARGETS,
    MultiTargetValvularClassifier,
    auroc_safe,
    label_arrays,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train_valvular_probes")


def load_embeddings(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (rows kept, ecg, echo) for rows with a finite embedding in both modalities.

    A linear probe needs one vector per study, so clip-level echo embeddings
    ``(N_clips, D)`` are mean-pooled over clips.
    """
    df = paired_rows(df)
    if df.empty:
        raise SystemExit("no manifest row has both embeddings; check the subject_id join")
    ecg = np.stack([embedding_array(v) for v in df["ecg_embedding"]])
    echo_rows = [embedding_array(v) for v in df["echo_embedding"]]
    if any(v.ndim == 2 for v in echo_rows):
        log.info("clip-level echo embeddings: mean-pooling clips to one vector per study")
        echo_rows = [v.mean(axis=0) if v.ndim == 2 else v for v in echo_rows]
    echo = np.stack(echo_rows)
    return df, ecg, echo


def add_age_bands(df: pd.DataFrame) -> pd.DataFrame:
    edges = [18, 40, 55, 65, 75, 90, float("inf")]
    labels = ["18-39", "40-54", "55-64", "65-74", "75-89", "90+"]
    age = pd.to_numeric(df["age"], errors="coerce")
    df["age_band"] = pd.cut(age, bins=edges, labels=labels, right=False).astype(str)
    return df


def evaluate_fairness(test_df: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict:
    fairness = {}
    for target, name in VALVULAR_TARGETS:
        target_res = {}
        y, known = label_arrays(test_df[target])
        score = preds[target]
        overall_auc = auroc_safe(y[known], score[known])
        target_res["overall_auroc"] = round(overall_auc, 4)

        for strat_col, strat_name in [("sex", "Sex"), ("age_band", "Age Band"), ("race", "Race")]:
            strata = {}
            # rows with no label for this target belong to neither class
            for group_val, grp in test_df[known].groupby(strat_col):
                if pd.isna(group_val) or group_val in ("UNKNOWN", "nan"):
                    continue
                sub_idx = grp.index
                sub_y = y[sub_idx]
                sub_score = score[sub_idx]
                n_pos = int(sub_y.sum())
                if n_pos >= 5 and (len(sub_y) - n_pos) >= 5:
                    auc = auroc_safe(sub_y, sub_score)
                    strata[str(group_val)] = {
                        "n": len(grp),
                        "n_pos": n_pos,
                        "prevalence": round(float(sub_y.mean()), 4),
                        "auroc": round(auc, 4),
                    }
            target_res[strat_name] = strata
        fairness[target] = target_res
    return fairness


def mfa_dropout_report(y_true, known, full_prob, drop_echo_prob, name: str) -> dict:
    """Loud vs. silent misses induced by dropping echo, on rows that have a label."""
    y_true, full_prob, drop_echo_prob = y_true[known], full_prob[known], drop_echo_prob[known]

    was_correct = (full_prob >= 0.5) == y_true
    now_wrong = (drop_echo_prob >= 0.5) != y_true
    induced_critical = was_correct & now_wrong & y_true  # Missed positive case

    silent_miss = induced_critical & (drop_echo_prob < 0.35)  # Confidently declared negative
    loud_miss = induced_critical & (drop_echo_prob >= 0.35)  # Near threshold

    return {
        "target": name,
        "test_positive_cases": int(y_true.sum()),
        "induced_critical_misses_on_echo_drop": int(induced_critical.sum()),
        "silent_misses": int(silent_miss.sum()),
        "loud_misses": int(loud_miss.sum()),
        "silent_miss_rate": round(float(silent_miss.sum() / max(1, induced_critical.sum())), 4),
    }


def main():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=str(repo_root / "data" / "processed" / "valvular_echo_hubert_manifest.parquet"),
    )
    parser.add_argument("--out-dir", default=str(repo_root / "results" / "valvular"))
    parser.add_argument("--logs-dir", default=str(repo_root / "logs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = Path(args.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading valvular manifest: %s", args.manifest)
    df = pd.read_parquet(args.manifest)
    df, ecg_emb, echo_emb = load_embeddings(df)
    add_age_bands(df)
    fused_emb = np.concatenate([echo_emb, ecg_emb], axis=1)

    # Split indices
    tr_mask = (df["split"] == "train").to_numpy()
    va_mask = (df["split"] == "val").to_numpy()
    te_mask = (df["split"] == "test").to_numpy()

    y_dict_tr = {t: df.loc[tr_mask, t].to_numpy() for t, _ in VALVULAR_TARGETS}
    y_dict_te = {t: df.loc[te_mask, t].to_numpy() for t, _ in VALVULAR_TARGETS}
    # inner CV folds are grouped by patient, as the outer split is
    groups_tr = df.loc[tr_mask, "subject_id"].to_numpy()
    # test intervals resample patients, so every test study needs its patient id
    groups_te = df.loc[te_mask, "subject_id"].to_numpy()
    if pd.isna(groups_te).any():
        raise SystemExit("test rows without subject_id; patient-level intervals need it")

    def fit_probe(X: np.ndarray) -> MultiTargetValvularClassifier:
        return MultiTargetValvularClassifier(seed=args.seed).fit(X[tr_mask], y_dict_tr, groups_tr)

    log.info("1. Training Multi-Target ECG-Only Probe...")
    ecg_probe = fit_probe(ecg_emb)
    ecg_eval_te = ecg_probe.evaluate(ecg_emb[te_mask], y_dict_te, groups=groups_te)

    log.info("2. Training Multi-Target Echo-Only Probe...")
    echo_probe = fit_probe(echo_emb)
    echo_eval_te = echo_probe.evaluate(echo_emb[te_mask], y_dict_te, groups=groups_te)

    log.info("3. Training Multi-Target Fused Multimodal Probe (Echo + ECG)...")
    fused_probe = fit_probe(fused_emb)
    fused_eval_te = fused_probe.evaluate(fused_emb[te_mask], y_dict_te, groups=groups_te)

    # Missing modality simulation: the dropped block is zeroed after the scaler, i.e. set
    # to its training mean. Zeroing the raw embedding would reach the model as -mean/std.
    log.info("4. Evaluating Missing-Modality Robustness (Drop-Echo vs. Drop-ECG)...")
    echo_cols = np.arange(echo_emb.shape[1])
    ecg_cols = np.arange(echo_emb.shape[1], fused_emb.shape[1])
    drop_echo_eval = fused_probe.evaluate(
        fused_emb[te_mask], y_dict_te, masked_columns=echo_cols, groups=groups_te
    )
    drop_ecg_eval = fused_probe.evaluate(
        fused_emb[te_mask], y_dict_te, masked_columns=ecg_cols, groups=groups_te
    )

    # Summary table
    table_rows = []
    for target, name in VALVULAR_TARGETS:
        table_rows.append(
            {
                "Target": name,
                "Full (Echo+ECG) AUROC": f"{fused_eval_te[target].auroc:.3f} [{fused_eval_te[target].auroc_ci95[0]:.3f}, {fused_eval_te[target].auroc_ci95[1]:.3f}]",
                "Drop-ECG (Echo only) AUROC": f"{drop_ecg_eval[target].auroc:.3f}",
                "Drop-Echo (ECG only) AUROC": f"{drop_echo_eval[target].auroc:.3f}",
                "ECG-Only Baseline AUROC": f"{ecg_eval_te[target].auroc:.3f}",
                "Echo-Only Baseline AUROC": f"{echo_eval_te[target].auroc:.3f}",
            }
        )

    summary_df = pd.DataFrame(table_rows)
    summary_df.to_csv(out_dir / "valvular_summary_table.csv", index=False)

    # Modality Failure Analysis (MFA - Loud vs. Silent)
    log.info("5. Computing Loud vs. Silent Failure Attribution...")
    mfa_report = {}
    test_df = df[te_mask].reset_index(drop=True)

    for target, name in VALVULAR_TARGETS:
        y_true, known = label_arrays(test_df[target])
        mfa_report[target] = mfa_dropout_report(
            y_true,
            known,
            fused_eval_te[target].probabilities,
            drop_echo_eval[target].probabilities,
            name,
        )

    with (out_dir / "mfa_dropout_report.json").open("w") as f:
        json.dump(mfa_report, f, indent=2)

    # Fairness audit
    log.info("6. Computing Demographic Fairness Audit...")
    fused_probs = {t: fused_eval_te[t].probabilities for t, _ in VALVULAR_TARGETS}
    fairness = evaluate_fairness(test_df, fused_probs)
    with (out_dir / "fairness_audit.json").open("w") as f:
        json.dump(fairness, f, indent=2)

    # Full metrics JSON
    metrics_payload = {
        "task": "Task_B_Valvular_Hemodynamic_Disease",
        "n_train": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_test": int(te_mask.sum()),
        "n_test_patients": int(pd.unique(groups_te).size),
        "bootstrap_resampling_unit": "patient",
        "missing_modality_masking": "standardized space (masked block set to its training mean)",
        "inner_cv": {
            "splitter": "StratifiedGroupKFold on subject_id",
            "folds": {
                "fused_multimodal": fused_probe.cv_folds_,
                "ecg_only": ecg_probe.cv_folds_,
                "echo_only": echo_probe.cv_folds_,
            },
        },
        "n_train_rows_without_label": fused_probe.n_missing_label_,
        "fused_multimodal": {t: fused_eval_te[t].to_dict() for t, _ in VALVULAR_TARGETS},
        "ecg_only": {t: ecg_eval_te[t].to_dict() for t, _ in VALVULAR_TARGETS},
        "echo_only": {t: echo_eval_te[t].to_dict() for t, _ in VALVULAR_TARGETS},
        "missing_modality_drop_echo": {t: drop_echo_eval[t].to_dict() for t, _ in VALVULAR_TARGETS},
        "missing_modality_drop_ecg": {t: drop_ecg_eval[t].to_dict() for t, _ in VALVULAR_TARGETS},
        "mfa_dropout_loud_vs_silent": mfa_report,
    }

    with (out_dir / "metrics.json").open("w") as f:
        json.dump(metrics_payload, f, indent=2)

    # Save model checkpoints
    dump(
        {"fused_probe": fused_probe, "ecg_probe": ecg_probe, "echo_probe": echo_probe},
        out_dir / "valvular_probes.joblib",
    )
    log.info("Saved probe checkpoints and metrics to %s", out_dir)

    print("\n" + "=" * 70)
    print("TASK B: VALVULAR HEMODYNAMIC DISEASE RESULTS TABLE")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)
    print("\nLOUD VS. SILENT MISSING-MODALITY DROPOUT PROFILE (Echo Dropped):")
    for t, rep in mfa_report.items():
        print(
            f"  - {rep['target']:32s}: Induced Misses = {rep['induced_critical_misses_on_echo_drop']:2d} | Silent = {rep['silent_misses']:2d} ({rep['silent_miss_rate'] * 100:.1f}%) | Loud = {rep['loud_misses']:2d}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
