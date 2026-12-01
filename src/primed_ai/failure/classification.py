"""Classification mode of the modality-failure harness (E16, #98).

``core.analyze_modality_failure`` is written around a continuous prediction and a gate
threshold on it (LVEF <= 40). A binary gate scored directly as a probability (AS / MR / TR
moderate-or-severe) needs the same three views, defined on the probability instead:

1. **Failure taxonomy** -- on the gate *decision* ``p >= operating_threshold``.
   ``critical`` = decision wrong, split into ``missed_disease`` (false negative) and
   ``false_alarm`` (false positive). ``imprecise`` = decision right, but the probability
   sits within ``precision_margin`` of the operating threshold **in logit units**: right,
   but barely. ``correct`` = decision right and at least that far from the threshold. Same
   three category names as the regression mode. Measured from the threshold rather than
   from the 0/1 label so the rule is symmetric: at low prevalence a well-calibrated true
   positive can sit at p = 0.3 and is not "imprecise" for it, and a negative at p just
   under the threshold is not "correct" for being close to 0.
2. **Complementarity** -- on a proper score. The Brier score plays the role MAE plays in the
   regression mode (marginal value, per-example winners, the subset matrix); log loss is
   reported beside it.
3. **Dropout profile (loud vs. silent)** -- a newly-wrong decision under a dropped modality is
   *silent* when the degraded probability sits at least ``confidence_margin`` from the
   operating threshold **in logit units** on the wrong side, else *loud*. Logits, not raw
   probability, because at 10-15% prevalence the threshold sits near 0 and a fixed
   probability margin would mean very different things on its two sides. Both error
   directions are counted separately: a missed lesion and an unnecessary referral are not
   the same clinical cost.

Two rules this module enforces rather than leaves to the caller:

- The operating threshold is chosen on **validation** (``choose_operating_threshold``) and
  passed in. There is no default of 0.5.
- The probabilities should be calibrated (fit on validation only); the loud/silent view reads
  distance from the threshold, which only means something on a calibrated scale. The caller
  states how (``calibration=...``) and the report records it.

The regression mode in ``core.py`` is untouched; its outputs do not change.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Callable

import numpy as np

from .core import CATEGORIES

PredictProbaFn = Callable[[frozenset], np.ndarray]
THRESHOLD_RULES = ("youden", "sensitivity")
# Silent rate is also read out at these margins (logits), next to the chosen one, the way the
# regression mode states its delta and kappa.
REPORTED_MARGINS = (0.5, 1.0, 2.0)
_EPS = 1e-6


def _binary_labels(labels, name: str) -> np.ndarray:
    """Labels as a bool array, refusing missing or non-binary values.

    ``np.asarray(labels).astype(bool)`` would read NaN as True, so a target with unlabelled
    rows (an ungraded valve) would silently count them as positives. Unlabelled rows must be
    dropped per target before scoring.
    """
    try:
        y = np.asarray(labels, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name}: labels must be 0/1 or True/False ({err})") from None
    missing = int((~np.isfinite(y)).sum())
    if missing:
        raise ValueError(
            f"{name}: {missing} of {y.size} labels are missing or non-finite. Drop rows "
            "with an unknown label for this target before scoring (filter per target, "
            "e.g. with the known-label mask), rather than letting them count as a class."
        )
    bad = sorted(set(np.unique(y).tolist()) - {0.0, 1.0})
    if bad:
        raise ValueError(f"{name}: labels must be 0/1 or True/False, found {bad[:5]}")
    return y.astype(bool)


# --------------------------------------------------------------------------------------
# Operating threshold (chosen on validation)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OperatingThreshold:
    """An operating threshold and the validation evidence it was chosen on."""

    threshold: float
    rule: str
    target_sensitivity: float | None
    val_sensitivity: float
    val_specificity: float
    val_n: int
    val_positives: int
    min_val_positives: int | None = None
    low_val_positives: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("threshold", "val_sensitivity", "val_specificity"):
            d[k] = round(float(d[k]), 6)
        return d


def choose_operating_threshold(
    y_val,
    p_val,
    *,
    rule: str = "youden",
    target_sensitivity: float | None = None,
    min_val_positives: int = 10,
    allow_low_val_positives: bool = False,
) -> OperatingThreshold:
    """Pick the gate's operating threshold on validation predictions.

    The decision is ``p >= threshold``. Candidate thresholds are the distinct validation
    probabilities, so the chosen one is always achievable on the data it was picked on.

    ``rule="youden"`` maximises sensitivity + specificity - 1; ties go to the higher
    threshold (fewer referrals at equal J).

    ``rule="sensitivity"`` takes the highest threshold whose validation sensitivity is at
    least ``target_sensitivity`` -- the screening framing, where a miss costs more than an
    unnecessary echo.

    With fewer than ``min_val_positives`` validation positives the threshold is close to
    arbitrary, so this raises. ``allow_low_val_positives=True`` turns that into a warning and
    the result carries ``low_val_positives=True``, so the report shows it.
    """
    if rule not in THRESHOLD_RULES:
        raise ValueError(f"rule must be one of {THRESHOLD_RULES}, got {rule!r}")
    if rule == "sensitivity":
        if target_sensitivity is None or not 0.0 < target_sensitivity <= 1.0:
            raise ValueError("rule='sensitivity' needs target_sensitivity in (0, 1]")
    elif target_sensitivity is not None:
        raise ValueError("target_sensitivity only applies to rule='sensitivity'")

    if min_val_positives < 1:
        raise ValueError("min_val_positives must be at least 1")
    y = _binary_labels(y_val, "y_val")
    p = np.asarray(p_val, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f"y_val and p_val shapes differ: {y.shape} vs {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("p_val contains non-finite values")
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"validation needs both classes to choose a threshold (positives={n_pos}, "
            f"negatives={n_neg})"
        )
    low = n_pos < min_val_positives
    if low:
        message = (
            f"only {n_pos} validation positives (floor {min_val_positives}); a threshold "
            "chosen on so few cases is close to arbitrary"
        )
        if not allow_low_val_positives:
            raise ValueError(message + ". Pass allow_low_val_positives=True to proceed anyway.")
        warnings.warn(message, stacklevel=2)

    cands = np.unique(p)  # ascending
    pred = p[None, :] >= cands[:, None]  # C x N
    sens = (pred & y[None, :]).sum(axis=1) / n_pos
    spec = (~pred & ~y[None, :]).sum(axis=1) / n_neg

    if rule == "youden":
        j = sens + spec - 1.0
        best = np.flatnonzero(np.isclose(j, j.max()))
        idx = int(best[-1])  # highest threshold among ties
    else:
        # sensitivity is non-increasing in the threshold, and the lowest candidate hits 1.0
        ok = np.flatnonzero(sens >= target_sensitivity - 1e-12)
        idx = int(ok[-1])

    return OperatingThreshold(
        threshold=float(cands[idx]),
        rule=rule,
        target_sensitivity=target_sensitivity,
        val_sensitivity=float(sens[idx]),
        val_specificity=float(spec[idx]),
        val_n=int(len(y)),
        val_positives=n_pos,
        min_val_positives=min_val_positives,
        low_val_positives=low,
    )


# --------------------------------------------------------------------------------------
# Per-example quantities
# --------------------------------------------------------------------------------------


def _check_proba(p: np.ndarray, name: str) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError(f"{name}: non-finite probabilities")
    if (p < 0).any() or (p > 1).any():
        raise ValueError(f"{name}: probabilities must lie in [0, 1]")
    return p


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(p) - np.log1p(-p)


def brier(y, p) -> np.ndarray:
    """Per-example Brier score ``(p - y)^2``."""
    return (np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2


def log_loss(y, p) -> np.ndarray:
    """Per-example log loss, with probabilities clipped to ``[1e-6, 1 - 1e-6]``."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return -(y * np.log(p) + (1.0 - y) * np.log1p(-p))


def classify_gate_taxonomy(y, proba, *, threshold: float, precision_margin: float) -> np.ndarray:
    """Per-example category for a probability gate.

    ``critical``  : the decision ``proba >= threshold`` is wrong.
    ``imprecise`` : decision right, but ``|logit(proba) - logit(threshold)| < precision_margin``.
    ``correct``   : decision right and at least ``precision_margin`` logits from the threshold.

    The same distance is used for both classes, so positives and negatives are judged
    symmetrically around the operating threshold.
    """
    y = _binary_labels(y, "y")
    proba = np.asarray(proba, dtype=float)
    wrong = (proba >= threshold) != y
    distance = np.abs(_logit(proba) - float(_logit(threshold)))
    return np.where(
        wrong, "critical", np.where(distance >= precision_margin, "correct", "imprecise")
    )


def _counts(cats: np.ndarray) -> dict:
    return {c: int(np.sum(cats == c)) for c in CATEGORIES}


def _rate(num: int, den: int):
    return round(float(num / den), 4) if den else None


# --------------------------------------------------------------------------------------
# Report + analysis
# --------------------------------------------------------------------------------------


@dataclass
class ClassificationFailureReport:
    """Serializable classification-mode report (raw probabilities kept in ``predictions``)."""

    modalities: list
    n: int
    n_positive: int
    operating_threshold: dict
    precision_margin: float
    confidence_margin: float
    calibration: str | None
    conditions: dict
    complementarity: dict
    dropout: dict
    predictions: dict = field(default_factory=dict, repr=False)
    threshold_rule_nonstandard: bool = False

    def to_dict(self) -> dict:
        return {
            "task": "modality_failure_analysis",
            "task_type": "classification",
            "modalities": self.modalities,
            "n": self.n,
            "n_positive": self.n_positive,
            "prevalence": round(self.n_positive / self.n, 4) if self.n else None,
            "operating_threshold": self.operating_threshold,
            "threshold_rule_nonstandard": self.threshold_rule_nonstandard,
            "decision_rule": "positive if probability >= operating_threshold.threshold",
            "precision_margin": self.precision_margin,
            "precision_margin_scale": "logit",
            "confidence_margin": self.confidence_margin,
            "confidence_margin_scale": "logit",
            "calibration": self.calibration,
            "conditions": self.conditions,
            "complementarity": self.complementarity,
            "dropout": self.dropout,
        }


def analyze_classification_failure(
    modalities,
    labels,
    predict_proba_fn: PredictProbaFn,
    *,
    operating_threshold: OperatingThreshold,
    precision_margin: float = 1.0,
    confidence_margin: float = 1.0,
    calibration: str | None = None,
    groups: dict | None = None,
) -> ClassificationFailureReport:
    """Run the three modality-failure views on a binary gate scored as a probability.

    Parameters
    ----------
    modalities : modality names, or any mapping keyed by them (values are never read).
    labels : binary ground truth (True = disease present).
    predict_proba_fn : ``predict_proba_fn(present: frozenset[str]) -> np.ndarray`` -- the
        probability of disease per example with only ``present`` modalities available.
    operating_threshold : from ``choose_operating_threshold`` on validation. Required; a bare
        float is refused so the threshold always travels with how it was chosen.
    precision_margin : ``imprecise`` vs ``correct`` cut for a correct decision, in logit
        units from the operating threshold. A right decision closer than this is
        ``imprecise``. The default 1.0 matches ``confidence_margin``, so "right but within
        one logit" and "wrong by less than one logit" (loud) mirror each other.
    confidence_margin : loud-vs-silent cut, in logit units from the threshold. A newly-wrong
        decision whose degraded probability sits at least this far on the wrong side is
        *silent*; closer is *loud*. 1.0 = odds a factor of e from the threshold odds. Each
        dropout entry also carries ``silent_by_margin``: the same split at 0.5, 1.0 and 2.0
        logits and at this margin.
    calibration : how the probabilities were calibrated (e.g. ``"platt_on_validation"``),
        or ``None`` if they were not. Recorded, not applied.
    groups : optional ``{attribute: array}`` for per-stratum win attribution.
    """
    if not isinstance(operating_threshold, OperatingThreshold):
        raise TypeError(
            "operating_threshold must come from choose_operating_threshold() on validation; "
            "a bare number (and 0.5 in particular) is not accepted"
        )
    if not precision_margin >= 0:
        raise ValueError("precision_margin must be >= 0")
    if not confidence_margin >= 0:
        raise ValueError("confidence_margin must be >= 0")
    modalities = list(modalities)
    if len(modalities) < 2:
        raise ValueError("Need >= 2 modalities for failure attribution / dropout analysis.")

    y = _binary_labels(labels, "labels")
    yf = y.astype(float)
    n = int(len(y))
    t = float(operating_threshold.threshold)
    allm = frozenset(modalities)

    needed = {allm}
    for m in modalities:
        needed.add(frozenset({m}))
        needed.add(allm - {m})
    for a, b in combinations(modalities, 2):
        needed.add(frozenset({a, b}))
    preds = {}
    for s in needed:
        p = _check_proba(predict_proba_fn(s), f"subset {sorted(s)}")
        if p.shape != y.shape:
            raise ValueError(f"subset {sorted(s)}: {p.shape} predictions for {y.shape} labels")
        preds[s] = p
    full = preds[allm]
    brier_full = brier(yf, full)

    # --- 1. Per-condition taxonomy on the gate decision ---------------------------------
    def _condition(p) -> dict:
        cats = classify_gate_taxonomy(y, p, threshold=t, precision_margin=precision_margin)
        decision = p >= t
        return {
            "brier": round(float(brier(yf, p).mean()), 4),
            "log_loss": round(float(log_loss(yf, p).mean()), 4),
            "sensitivity": _rate(int((decision & y).sum()), int(y.sum())),
            "specificity": _rate(int((~decision & ~y).sum()), int((~y).sum())),
            "taxonomy": _counts(cats),
            "critical_by_direction": {
                "missed_disease": int((~decision & y).sum()),
                "false_alarm": int((decision & ~y).sum()),
            },
        }

    conditions = {"full": _condition(full)}
    for m in modalities:
        conditions[f"drop_{m}"] = _condition(preds[allm - {m}])

    # --- 2. Complementarity on the Brier score ------------------------------------------
    solo_brier = {m: brier(yf, preds[frozenset({m})]) for m in modalities}
    drop_brier = {m: brier(yf, preds[allm - {m}]) for m in modalities}
    marginal_value = {
        m: round(float(drop_brier[m].mean() - brier_full.mean()), 4) for m in modalities
    }
    solo_mean = {m: round(float(solo_brier[m].mean()), 4) for m in modalities}
    solo_log_loss = {
        m: round(float(log_loss(yf, preds[frozenset({m})]).mean()), 4) for m in modalities
    }

    drop_minus_full = np.stack([drop_brier[m] - brier_full for m in modalities], axis=1)
    winner_idx = np.argmax(drop_minus_full, axis=1)
    winners = {m: int(np.sum(winner_idx == i)) for i, m in enumerate(modalities)}

    matrix = []
    for a in modalities:
        row = []
        for b in modalities:
            subset = frozenset({a}) if a == b else frozenset({a, b})
            row.append(round(float(brier(yf, preds[subset]).mean()), 4))
        matrix.append(row)

    complementarity = {
        "score": "brier",
        "full_brier": round(float(brier_full.mean()), 4),
        "full_log_loss": round(float(log_loss(yf, full).mean()), 4),
        "solo_brier": solo_mean,
        "solo_log_loss": solo_log_loss,
        "marginal_value": marginal_value,
        "fusion_gain_vs_best_solo": round(min(solo_mean.values()) - float(brier_full.mean()), 4),
        "per_example_winners": winners,
        "matrix": {"modalities": modalities, "values": matrix},
    }
    if groups:
        complementarity["winners_by_group"] = {
            attr: {
                str(g): {
                    modalities[i]: int(np.sum(winner_idx[np.asarray(arr) == g] == i))
                    for i in range(len(modalities))
                }
                for g in np.unique(np.asarray(arr))
            }
            for attr, arr in groups.items()
        }

    # --- 3. Dropout profile: loud vs. silent, both directions ---------------------------
    full_right = (full >= t) == y
    logit_t = float(_logit(t))
    dropout = {}
    for m in modalities:
        p_drop = preds[allm - {m}]
        now_wrong = (p_drop >= t) != y
        induced = full_right & now_wrong
        distance = np.abs(_logit(p_drop) - logit_t)  # deployment-observable
        silent = induced & (distance >= confidence_margin)
        loud = induced & (distance < confidence_margin)

        def _direction(mask: np.ndarray) -> dict:
            ind, sil, lou = induced & mask, silent & mask, loud & mask
            return {
                "induced": int(ind.sum()),
                "silent": int(sil.sum()),
                "loud": int(lou.sum()),
                "silent_rate": _rate(int(sil.sum()), int(ind.sum())),
            }

        margins = sorted(set(REPORTED_MARGINS) | {float(confidence_margin)})
        by_margin = {}
        for margin in margins:
            sil = induced & (distance >= margin)
            by_margin[f"{margin:g}"] = {
                "silent": int(sil.sum()),
                "loud": int((induced & ~sil).sum()),
                "silent_rate": _rate(int(sil.sum()), int(induced.sum())),
            }

        dropout[f"drop_{m}"] = {
            "induced_critical": int(induced.sum()),
            "silent": int(silent.sum()),
            "loud": int(loud.sum()),
            "silent_rate": _rate(int(silent.sum()), int(induced.sum())),
            "missed_disease": _direction(y),
            "false_alarm": _direction(~y),
            "mean_probability_shift": round(float(np.abs(p_drop - full).mean()), 4),
            "brier_increase": round(float(drop_brier[m].mean() - brier_full.mean()), 4),
            # The same induced failures split at other margins (logits), so the silent rate
            # can be read off at more than one cut. Keys are the margin as written by ``:g``.
            "silent_by_margin": by_margin,
        }

    return ClassificationFailureReport(
        modalities=modalities,
        n=n,
        n_positive=int(y.sum()),
        operating_threshold=operating_threshold.to_dict(),
        precision_margin=precision_margin,
        confidence_margin=confidence_margin,
        calibration=calibration,
        conditions=conditions,
        complementarity=complementarity,
        dropout=dropout,
        threshold_rule_nonstandard=operating_threshold.rule not in THRESHOLD_RULES,
        predictions={
            "__labels__": y,
            **{",".join(sorted(s)): p for s, p in preds.items()},
        },
    )


# --------------------------------------------------------------------------------------
# Planted structure, for validating the classification mode
# --------------------------------------------------------------------------------------


def make_synthetic_binary_multimodal(
    n: int = 1500,
    dim: int = 16,
    seed: int = 0,
    prevalence: float = 0.15,
    echo_strength: float = 2.5,
    ecg_strength: float = 0.6,
    ecg_only_frac: float = 0.18,
):
    """Binary-gate analogue of ``demo.make_synthetic_multimodal``.

    A latent severity drives both the label (top ``prevalence`` fraction is diseased) and
    the embeddings: echo carries it strongly, ECG weakly, except on an ECG-only subset where
    echo is pure noise and ECG carries it strongly. Returns ``(embeddings, labels, planted)``.
    """
    rng = np.random.default_rng(seed)
    severity = rng.standard_normal(n)
    labels = severity >= np.quantile(severity, 1.0 - prevalence)

    echo_dir = rng.standard_normal(dim)
    echo_dir /= np.linalg.norm(echo_dir)
    ecg_dir = rng.standard_normal(dim)
    ecg_dir /= np.linalg.norm(ecg_dir)

    echo = rng.standard_normal((n, dim)) + echo_strength * np.outer(severity, echo_dir)
    ecg = rng.standard_normal((n, dim)) + ecg_strength * np.outer(severity, ecg_dir)

    ecg_only = rng.random(n) < ecg_only_frac
    echo[ecg_only] = rng.standard_normal((int(ecg_only.sum()), dim))
    ecg[ecg_only] += 1.8 * np.outer(severity[ecg_only], ecg_dir)

    embeddings = {"echo": echo.astype(np.float32), "ecg": ecg.astype(np.float32)}
    planted = {"ecg_only_idx": np.where(ecg_only)[0], "echo_dominant_globally": True}
    return embeddings, labels, planted


def masked_logistic_predict_proba_fn(embeddings: dict, labels, train_mask, C: float = 1.0):
    """One logistic regression on the concatenated embeddings; absent modalities zeroed at
    inference. The classification counterpart of ``demo.masked_ridge_predict_fn``: a single
    deployed model scored under missing inputs, with no per-condition refit.
    """
    from sklearn.linear_model import LogisticRegression

    mods = list(embeddings)
    cols, off = {}, 0
    for m in mods:
        d = embeddings[m].shape[1]
        cols[m] = slice(off, off + d)
        off += d
    X = np.concatenate([np.asarray(embeddings[m], dtype=float) for m in mods], axis=1)
    y = np.asarray(labels).astype(int)
    train_mask = np.asarray(train_mask, dtype=bool)
    model = LogisticRegression(C=C, max_iter=2000).fit(X[train_mask], y[train_mask])

    def predict_proba_fn(present: frozenset) -> np.ndarray:
        Xm = X.copy()
        for m in mods:
            if m not in present:
                Xm[:, cols[m]] = 0.0
        return model.predict_proba(Xm)[:, 1]

    return predict_proba_fn


def planted_dropout_case(threshold: float = 0.2, margin: float = 1.0):
    """Hand-built probabilities whose loud/silent split is known exactly.

    Two modalities. The full model gets every example right with room to spare. Dropping **echo** plants, per error direction, a known
    number of silent failures (``margin + 1`` logits past the threshold), loud failures
    (``margin / 2`` logits past it) and examples that stay right. Dropping **ECG** changes
    nothing. Solo probabilities equal the matching drop condition (two modalities).

    Returns ``(labels, predict_proba_fn, operating_threshold, expected)``.
    """
    lt = float(_logit(threshold))

    def at(offset: float) -> float:
        return float(1.0 / (1.0 + np.exp(-(lt + offset))))

    # (label, full_offset, drop_echo_offset) per block, offset in logits from the threshold
    blocks = {
        "pos_silent_miss": (True, +3.0, -(margin + 1.0), 7),
        "pos_loud_miss": (True, +3.0, -margin / 2, 4),
        "pos_kept": (True, +3.0, +2.0, 9),
        "neg_silent_alarm": (False, -3.0, +(margin + 1.0), 3),
        "neg_loud_alarm": (False, -3.0, +margin / 2, 5),
        "neg_kept": (False, -3.0, -2.0, 30),
    }
    labels, full, drop_echo = [], [], []
    for lab, f_off, d_off, k in blocks.values():
        labels += [lab] * k
        full += [at(f_off)] * k
        drop_echo += [at(d_off)] * k
    labels = np.asarray(labels, dtype=bool)
    full = np.asarray(full)
    drop_echo = np.asarray(drop_echo)
    drop_ecg = full.copy()

    table = {
        frozenset({"echo", "ecg"}): full,
        frozenset({"ecg"}): drop_echo,  # echo dropped -> ECG alone
        frozenset({"echo"}): drop_ecg,  # ECG dropped -> echo alone
    }

    def predict_proba_fn(present: frozenset) -> np.ndarray:
        return table[frozenset(present)]

    op = OperatingThreshold(
        threshold=threshold,
        rule="planted",
        target_sensitivity=None,
        val_sensitivity=1.0,
        val_specificity=1.0,
        val_n=len(labels),
        val_positives=int(labels.sum()),
    )
    b = {k: v[3] for k, v in blocks.items()}
    expected = {
        "drop_echo": {
            "induced_critical": b["pos_silent_miss"]
            + b["pos_loud_miss"]
            + b["neg_silent_alarm"]
            + b["neg_loud_alarm"],
            "missed_disease": {"silent": b["pos_silent_miss"], "loud": b["pos_loud_miss"]},
            "false_alarm": {"silent": b["neg_silent_alarm"], "loud": b["neg_loud_alarm"]},
        },
        "drop_ecg": {"induced_critical": 0},
    }
    return labels, predict_proba_fn, op, expected


def _imprecise_share_by_class(y, p, threshold: float, precision_margin: float = 1.0) -> dict:
    """Share of right decisions that are ``imprecise``, separately for each class."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype=float)
    cats = classify_gate_taxonomy(y, p, threshold=threshold, precision_margin=precision_margin)
    right_pos = (p >= threshold) & y
    right_neg = (p < threshold) & ~y
    pos = float(np.mean(cats[right_pos] == "imprecise")) if right_pos.any() else 0.0
    neg = float(np.mean(cats[right_neg] == "imprecise")) if right_neg.any() else 0.0
    return {"imprecise_share_right_positives": pos, "imprecise_share_right_negatives": neg}


def validate_planted_classification(seeds: int = 12) -> dict:
    """Multi-seed recovery check for the classification mode on planted data.

    Per seed: stratified 50/25/25 train/val/test split, masked logistic model, Platt-free
    probabilities (the model is already a logistic fit), Youden threshold on validation,
    harness on test. Reports how often the planted structure is recovered.
    """
    from .demo import stratified_train_mask

    rec = []
    for s in range(seeds):
        emb, y, planted = make_synthetic_binary_multimodal(seed=s)
        train = stratified_train_mask(y, 0.5, seed=s + 1000)
        rest = np.flatnonzero(~train)
        val_in_rest = stratified_train_mask(y[rest], 0.5, seed=s + 2000)
        val = np.zeros(len(y), dtype=bool)
        val[rest[val_in_rest]] = True
        test = ~train & ~val
        f = masked_logistic_predict_proba_fn(emb, y, train)
        p_full = f(frozenset({"echo", "ecg"}))
        op = choose_operating_threshold(y[val], p_full[val], rule="youden")
        d = analyze_classification_failure(
            ["echo", "ecg"],
            y[test],
            lambda present: f(present)[test],
            operating_threshold=op,
            calibration="none (logistic model probabilities)",
        ).to_dict()
        c = d["complementarity"]
        rec.append(
            {
                "threshold": op.threshold,
                "echo_more_valuable": c["marginal_value"]["echo"] > c["marginal_value"]["ecg"],
                "echo_wins_more": c["per_example_winners"]["echo"]
                > c["per_example_winners"]["ecg"],
                "ecg_wins_some": c["per_example_winners"]["ecg"] > 0,
                "drop_echo_induces_more": d["dropout"]["drop_echo"]["induced_critical"]
                >= d["dropout"]["drop_ecg"]["induced_critical"],
                "fusion_beats_best_solo": c["fusion_gain_vs_best_solo"] >= 0,
                "silent_rate_drop_echo": d["dropout"]["drop_echo"]["silent_rate"],
                **_imprecise_share_by_class(y[test], p_full[test], op.threshold),
            }
        )

    def frac(key):
        return round(sum(bool(r[key]) for r in rec) / len(rec), 3)

    rates = [r["silent_rate_drop_echo"] for r in rec if r["silent_rate_drop_echo"] is not None]
    thresholds = [r["threshold"] for r in rec]
    return {
        "seeds": seeds,
        "threshold_rule": "youden_on_validation",
        "operating_threshold_mean": round(float(np.mean(thresholds)), 4),
        "operating_threshold_range": [
            round(float(min(thresholds)), 4),
            round(float(max(thresholds)), 4),
        ],
        "echo_more_valuable_frac": frac("echo_more_valuable"),
        "echo_wins_more_frac": frac("echo_wins_more"),
        "ecg_wins_some_frac": frac("ecg_wins_some"),
        "drop_echo_induces_more_frac": frac("drop_echo_induces_more"),
        "fusion_beats_best_solo_frac": frac("fusion_beats_best_solo"),
        "silent_rate_drop_echo_mean": round(float(np.mean(rates)), 4) if rates else None,
        "precision_margin": 1.0,
        "confidence_margin": 1.0,
        "margin_scale": "logit",
        # Share of right decisions that are ``imprecise``, per class, averaged over seeds.
        # With the logit rule the two should be comparable; a |p - y| rule would push the
        # positive share up and the negative share to ~0 at this prevalence.
        "imprecise_share_right_positives_mean": round(
            float(np.mean([r["imprecise_share_right_positives"] for r in rec])), 4
        ),
        "imprecise_share_right_negatives_mean": round(
            float(np.mean([r["imprecise_share_right_negatives"] for r in rec])), 4
        ),
    }
