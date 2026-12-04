"""Valvular Hemodynamic Disease Probes (Task B).

Implements multi-target classifiers for Aortic Stenosis (AS), Mitral Regurgitation (MR),
and Tricuspid Regurgitation (TR) on top of frozen foundation model embeddings (EchoJEPA + HuBERT-ECG).

Supports:
  1. ECG-only Probe (LogisticRegressionCV / MLP)
  2. Echo-only Probe (Attentive Pool / Ridge / LogReg)
  3. Multimodal Concat-MLP Probe
  4. Modality-Failure Analysis (MFA) on Valvular Gates
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from primed_ai.probes.common import resample_indices

log = logging.getLogger("valvular_probes")

VALVULAR_TARGETS = [
    ("as_moderate_or_severe", "Aortic Stenosis (Mod/Sev)"),
    ("mr_moderate_or_severe", "Mitral Regurgitation (Mod/Sev)"),
    ("tr_moderate_or_severe", "Tricuspid Regurgitation (Mod/Sev)"),
]


def label_arrays(values) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y, known)`` for one binary label column.

    ``known`` is False where the label is missing (NaN, None, pd.NA) and ``y`` is False
    there. Casting straight to bool turns NaN into a positive and None into a negative,
    so callers index with ``known`` instead of trusting ``y`` on those rows.
    """
    series = pd.Series(values).reset_index(drop=True)
    known = series.notna().to_numpy()
    y = np.zeros(len(series), dtype=bool)
    if known.any():
        present = pd.to_numeric(series[known]).astype(float).to_numpy()
        if not np.isin(present, (0.0, 1.0)).all():
            raise ValueError("binary label column holds values other than 0/1/True/False")
        y[known] = present == 1.0
    return y, known


def auroc_safe(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool)
    if y_true.any() and (~y_true).any():
        return float(roc_auc_score(y_true, y_score))
    return float("nan")


def auprc_safe(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool)
    if y_true.any() and (~y_true).any():
        return float(average_precision_score(y_true, y_score))
    return float("nan")


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable,
    n_bootstrap: int = 1000,
    seed: int = 42,
    groups=None,
) -> dict:
    """Percentile 95% interval for ``metric_fn`` over bootstrap resamples.

    ``groups`` (one id per row, normally ``subject_id``) makes it a cluster bootstrap:
    whole patients are drawn with replacement and every study of a drawn patient comes
    along, as in Task A's E07 (``probes.common.resample_indices``). The split keeps a
    patient on one side, but a patient can still have several studies in the test set,
    and those studies are not independent, so a row-level resample reads them as more
    evidence than they are and the interval comes out too narrow. Without ``groups``
    rows are drawn independently and the draws are the same as before.

    A resample that draws a single class has no defined AUROC. Those replicates are
    dropped, so the interval rests on ``n_replicates`` rather than ``n_bootstrap``;
    both are returned so the gap is visible (same convention as Task A's E07).
    """
    rng = np.random.default_rng(seed)
    scores = []
    n = len(y_true)
    draw = resample_indices(n, groups)
    for _ in range(n_bootstrap if n else 0):
        idx = draw(rng)
        val = metric_fn(y_true[idx], y_score[idx])
        if not np.isnan(val):
            scores.append(val)
    ci95 = [float("nan"), float("nan")]
    if scores:
        ci95 = [
            round(float(np.percentile(scores, 2.5)), 4),
            round(float(np.percentile(scores, 97.5)), 4),
        ]
    return {
        "ci95": ci95,
        "n_bootstrap": n_bootstrap,
        "resampling_unit": "row" if groups is None else "patient",
        "n_patients": None if groups is None else int(pd.unique(np.asarray(groups)).size),
        "n_replicates": len(scores),
        "n_discarded": n_bootstrap - len(scores),
    }


@dataclass
class ValvularEvaluationResult:
    target: str
    target_name: str
    prevalence: float
    auroc: float
    auroc_ci95: list[float]
    auprc: float
    brier: float
    probabilities: np.ndarray  # one per input row, including rows with no label
    label_known: np.ndarray  # False where the row had no label for this target
    n_bootstrap: int = 0
    resampling_unit: str = "row"
    n_patients: int | None = None  # distinct patients among the labelled rows
    n_auroc_replicates: int = 0
    n_auroc_discarded: int = 0

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "target_name": self.target_name,
            "n": int(self.label_known.sum()),
            "n_missing_label": int((~self.label_known).sum()),
            "n_patients": self.n_patients,
            "prevalence": round(self.prevalence, 4),
            "auroc": round(self.auroc, 4),
            "auroc_ci95": self.auroc_ci95,
            "n_bootstrap": self.n_bootstrap,
            "resampling_unit": self.resampling_unit,
            "n_auroc_replicates": self.n_auroc_replicates,
            "n_auroc_discarded": self.n_auroc_discarded,
            "auprc": round(self.auprc, 4),
            "brier_score": round(self.brier, 4),
        }


class MultiTargetValvularClassifier:
    """Trains independent regularized classifiers for each valvular disease target."""

    def __init__(self, cs=None, cv: int = 5, seed: int = 42):
        self.cs = np.logspace(-3, 2, 10) if cs is None else cs
        self.cv = cv
        self.seed = seed
        self.scaler = StandardScaler()
        self.models: dict[str, LogisticRegressionCV] = {}
        self.cv_folds_: dict[str, int] = {}
        self.n_missing_label_: dict[str, int] = {}

    def _inner_splits(self, y: np.ndarray, groups: np.ndarray, target: str) -> list:
        """Subject-grouped, class-stratified folds in which every fold can score an AUROC.

        Row-level folds put one patient's studies on both sides of the split, and a fold
        with no positive scores NaN, which makes the mean NaN for every C and leaves
        LogisticRegressionCV on the first C of the grid without saying so.
        """
        n_pos = np.unique(groups[y]).size
        n_neg = np.unique(groups[~y]).size
        most = min(self.cv, n_pos, n_neg)
        for n_splits in range(most, 1, -1):
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            splits = list(splitter.split(y, y, groups))
            if all(
                y[tr].any() and (~y[tr]).any() and y[va].any() and (~y[va]).any()
                for tr, va in splits
            ):
                if n_splits < self.cv:
                    log.warning(
                        "%s: %d-fold inner CV instead of %d (%d positive, %d negative subjects)",
                        target,
                        n_splits,
                        self.cv,
                        n_pos,
                        n_neg,
                    )
                return splits
        raise ValueError(
            f"{target}: cannot build subject-grouped CV folds with both classes "
            f"({n_pos} positive and {n_neg} negative subjects among {len(y)} labelled rows)"
        )

    def fit(
        self, X: np.ndarray, y_dict: dict[str, np.ndarray], groups: np.ndarray
    ) -> MultiTargetValvularClassifier:
        """Fit one classifier per target; ``groups`` is the ``subject_id`` of each row.

        Rows with no label for a target are left out of that target's fit.
        """
        groups = np.asarray(groups)
        if len(groups) != len(X):
            raise ValueError(f"groups has {len(groups)} entries for {len(X)} rows")
        Z = self.scaler.fit_transform(X)
        for target, name in VALVULAR_TARGETS:
            if target in y_dict:
                y, known = label_arrays(y_dict[target])
                self.n_missing_label_[target] = int((~known).sum())
                if not known.all():
                    log.warning(
                        "%s: %d of %d training rows have no label and are left out",
                        target,
                        (~known).sum(),
                        len(known),
                    )
                y_fit, g_fit = y[known], groups[known]
                splits = self._inner_splits(y_fit, g_fit, target)
                self.cv_folds_[target] = len(splits)
                clf = LogisticRegressionCV(
                    Cs=self.cs,
                    cv=splits,
                    max_iter=1500,
                    scoring="roc_auc",
                    random_state=self.seed,
                )
                clf.fit(Z[known], y_fit)
                self.models[target] = clf
        return self

    def predict_proba(self, X: np.ndarray, masked_columns=None) -> dict[str, np.ndarray]:
        """Predict; ``masked_columns`` are zeroed after scaling to simulate a missing modality.

        Zero in standardized space is the training mean, so the masked block adds nothing
        to the logit. Zeroing the raw input instead feeds the model ``-mean / std``.
        """
        Z = self.scaler.transform(X)
        if masked_columns is not None:
            Z[:, masked_columns] = 0.0
        out = {}
        for target, clf in self.models.items():
            out[target] = clf.predict_proba(Z)[:, 1]
        return out

    def evaluate(
        self,
        X: np.ndarray,
        y_dict: dict[str, np.ndarray],
        n_bootstrap: int = 1000,
        masked_columns=None,
        groups=None,
    ) -> dict[str, ValvularEvaluationResult]:
        """Score each target on its labelled rows.

        ``groups`` is the ``subject_id`` of each row of ``X``; with it the AUROC interval
        resamples patients rather than studies (see ``bootstrap_ci``).
        """
        probs = self.predict_proba(X, masked_columns=masked_columns)
        if groups is not None:
            groups = np.asarray(groups)
            if len(groups) != len(X):
                raise ValueError(f"groups has {len(groups)} entries for {len(X)} rows")
        results = {}
        for target, name in VALVULAR_TARGETS:
            if target in y_dict and target in probs:
                y_all, known = label_arrays(y_dict[target])
                y_true, score = y_all[known], probs[target][known]
                boot = bootstrap_ci(
                    y_true,
                    score,
                    auroc_safe,
                    n_bootstrap=n_bootstrap,
                    seed=self.seed,
                    groups=None if groups is None else groups[known],
                )
                results[target] = ValvularEvaluationResult(
                    target=target,
                    target_name=name,
                    prevalence=float(y_true.mean()) if len(y_true) else float("nan"),
                    auroc=auroc_safe(y_true, score),
                    auroc_ci95=boot["ci95"],
                    auprc=auprc_safe(y_true, score),
                    brier=float(brier_score_loss(y_true, score)) if len(y_true) else float("nan"),
                    probabilities=probs[target],
                    label_known=known,
                    n_bootstrap=boot["n_bootstrap"],
                    resampling_unit=boot["resampling_unit"],
                    n_patients=boot["n_patients"],
                    n_auroc_replicates=boot["n_replicates"],
                    n_auroc_discarded=boot["n_discarded"],
                )
        return results
