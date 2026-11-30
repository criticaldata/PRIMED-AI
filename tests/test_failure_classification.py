"""Classification mode of the failure harness (E16, #98): planted-structure recovery."""

from __future__ import annotations

import json

import numpy as np
import pytest

from primed_ai.failure.classification import (
    OperatingThreshold,
    analyze_classification_failure,
    brier,
    choose_operating_threshold,
    classify_gate_taxonomy,
    log_loss,
    make_synthetic_binary_multimodal,
    masked_logistic_predict_proba_fn,
    planted_dropout_case,
    validate_planted_classification,
)
from primed_ai.failure.demo import stratified_train_mask

# --- operating threshold ---------------------------------------------------------------


def test_youden_picks_the_separating_threshold():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.05, 0.08, 0.10, 0.12, 0.30, 0.40])
    op = choose_operating_threshold(y, p, rule="youden")
    # any threshold in (0.12, 0.30] separates perfectly; ties go to the highest candidate
    assert op.threshold == pytest.approx(0.30)
    assert op.val_sensitivity == 1.0 and op.val_specificity == 1.0
    assert op.rule == "youden" and op.val_positives == 2 and op.val_n == 6


def test_youden_at_low_prevalence_is_not_half():
    # well-separated scores at ~14% prevalence, all below 0.5: 0.5 would miss every case
    rng = np.random.default_rng(0)
    y = rng.random(700) < 0.14
    p = np.where(y, rng.uniform(0.15, 0.35, 700), rng.uniform(0.0, 0.2, 700))
    op = choose_operating_threshold(y, p)
    assert op.threshold < 0.5
    assert op.val_sensitivity > 0.7
    assert ((p >= 0.5) & y).sum() == 0  # the default the issue rules out catches nothing


def test_sensitivity_rule_meets_target_with_highest_threshold():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.6, 0.4, 0.2, 0.5, 0.3, 0.1, 0.05])
    op = choose_operating_threshold(y, p, rule="sensitivity", target_sensitivity=0.75)
    assert op.threshold == pytest.approx(0.4)  # 3/4 positives at >= 0.4, none higher reaches it
    assert op.val_sensitivity == pytest.approx(0.75)
    assert op.target_sensitivity == 0.75
    op_all = choose_operating_threshold(y, p, rule="sensitivity", target_sensitivity=1.0)
    assert op_all.threshold == pytest.approx(0.2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rule": "accuracy"},
        {"rule": "sensitivity"},
        {"rule": "sensitivity", "target_sensitivity": 1.5},
        {"rule": "youden", "target_sensitivity": 0.9},
    ],
)
def test_threshold_rule_arguments_are_checked(kwargs):
    with pytest.raises(ValueError):
        choose_operating_threshold([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], **kwargs)


def test_threshold_needs_both_classes_on_validation():
    with pytest.raises(ValueError, match="both classes"):
        choose_operating_threshold([0, 0, 0], [0.1, 0.2, 0.3])


# --- per-example quantities ------------------------------------------------------------


def test_gate_taxonomy_on_the_decision():
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([0.9, 0.3, 0.05, 0.6, 0.1])
    cats = classify_gate_taxonomy(y, p, threshold=0.2, precision_margin=1.0)
    # logit(0.2) = -1.39. 0.9 pos: 3.6 logits past -> correct. 0.3 pos: right decision but
    # only 0.54 logits past -> imprecise. 0.05 neg: 1.56 logits below -> correct.
    # 0.6 neg: false alarm. 0.1 pos: missed disease.
    assert list(cats) == ["correct", "imprecise", "correct", "critical", "critical"]


def test_precision_is_measured_from_the_threshold_not_the_label():
    # Low-prevalence threshold. A positive at p = 0.3 is 1.35 logits past t = 0.1 -> correct
    # (it is not "imprecise" for being far from 1). A negative at p = 0.08 is only 0.25
    # logits below t -> imprecise (it is not "correct" for being close to 0).
    cats = classify_gate_taxonomy(
        np.array([1, 0]), np.array([0.3, 0.08]), threshold=0.1, precision_margin=1.0
    )
    assert list(cats) == ["correct", "imprecise"]


def test_precision_rule_is_symmetric_between_classes():
    # Mirroring label, probability and threshold (y -> 1-y, p -> 1-p, t -> 1-t) leaves the
    # logit distance unchanged, so every category must be unchanged too.
    rng = np.random.default_rng(3)
    y = rng.random(500) < 0.3
    p = rng.uniform(0.01, 0.99, 500)
    t = 0.137  # no ties with p, so the mirrored decision is the exact complement
    a = classify_gate_taxonomy(y, p, threshold=t, precision_margin=1.0)
    b = classify_gate_taxonomy(~y, 1.0 - p, threshold=1.0 - t, precision_margin=1.0)
    assert list(a) == list(b)


def test_calibrated_low_prevalence_positives_are_not_systematically_imprecise():
    # Calibrated probabilities at ~13% prevalence, Youden threshold. A rule measured from the
    # 0/1 label (|p - y| > 0.5) marks most right-call positives imprecise (76% here) and no
    # right-call negative (0%). Measured from the threshold, both land near 37%.
    rng = np.random.default_rng(0)
    x = rng.standard_normal(4000)
    p = 1.0 / (1.0 + np.exp(-(-2.6 + 1.5 * x)))
    y = rng.random(4000) < p
    t = choose_operating_threshold(y, p).threshold
    cats = classify_gate_taxonomy(y, p, threshold=t, precision_margin=1.0)
    tp, tn = (p >= t) & y, (p < t) & ~y
    tp_rate = float(np.mean(cats[tp] == "imprecise"))
    tn_rate = float(np.mean(cats[tn] == "imprecise"))
    assert 0.1 < tp_rate < 0.7
    assert 0.1 < tn_rate < 0.7
    assert abs(tp_rate - tn_rate) < 0.2


def test_report_records_precision_margin_on_the_logit_scale():
    y, f, op, _ = planted_dropout_case()
    d = analyze_classification_failure(
        ["echo", "ecg"], y, f, operating_threshold=op, precision_margin=0.5
    ).to_dict()
    assert d["precision_margin"] == 0.5
    assert d["precision_margin_scale"] == "logit"
    assert "tolerance" not in d
    with pytest.raises(ValueError, match="precision_margin"):
        analyze_classification_failure(
            ["echo", "ecg"], y, f, operating_threshold=op, precision_margin=-1.0
        )


def test_proper_scores():
    y = np.array([1.0, 0.0])
    p = np.array([0.8, 0.8])
    assert brier(y, p) == pytest.approx([0.04, 0.64])
    assert log_loss(y, p) == pytest.approx([-np.log(0.8), -np.log(0.2)])


# --- planted exact case: loud / silent per direction -----------------------------------


def test_planted_case_recovers_exact_loud_silent_split_per_direction():
    y, f, op, expected = planted_dropout_case(threshold=0.2, margin=1.0)
    d = analyze_classification_failure(
        ["echo", "ecg"], y, f, operating_threshold=op, confidence_margin=1.0
    ).to_dict()

    de = d["dropout"]["drop_echo"]
    assert de["induced_critical"] == expected["drop_echo"]["induced_critical"]
    for direction in ("missed_disease", "false_alarm"):
        assert de[direction]["silent"] == expected["drop_echo"][direction]["silent"]
        assert de[direction]["loud"] == expected["drop_echo"][direction]["loud"]
    assert de["silent"] + de["loud"] == de["induced_critical"]
    assert d["dropout"]["drop_ecg"]["induced_critical"] == 0
    assert d["dropout"]["drop_ecg"]["silent_rate"] is None

    # full model is right everywhere; the drop-echo criticals split by direction
    assert d["conditions"]["full"]["taxonomy"]["critical"] == 0
    crit = d["conditions"]["drop_echo"]["critical_by_direction"]
    assert crit["missed_disease"] == 11 and crit["false_alarm"] == 8

    # echo is the only modality whose loss changes anything
    mv = d["complementarity"]["marginal_value"]
    assert mv["echo"] > 0 and mv["ecg"] == 0
    assert d["complementarity"]["per_example_winners"]["echo"] > 0


def test_margin_moves_cases_from_silent_to_loud():
    y, f, op, _ = planted_dropout_case(threshold=0.2, margin=1.0)
    strict = analyze_classification_failure(
        ["echo", "ecg"], y, f, operating_threshold=op, confidence_margin=5.0
    ).to_dict()
    # every planted miss sits < 5 logits from the threshold -> nothing is silent
    assert strict["dropout"]["drop_echo"]["silent"] == 0
    assert strict["dropout"]["drop_echo"]["loud"] == 19


def test_loud_silent_distance_is_in_logits_not_probability():
    # threshold 0.1. Two missed positives with the SAME probability gap (0.08) below the
    # threshold: 0.02 is ~1.7 logits away (silent at margin 1), 0.18 vs a threshold of 0.26
    # is ~0.47 logits (loud). A probability-scale margin could not tell them apart.
    op_low = OperatingThreshold(0.1, "fixture", None, 1.0, 1.0, 2, 1)
    y = np.array([True, False])
    full = np.array([0.6, 0.01])
    drop = np.array([0.02, 0.01])
    table = {
        frozenset({"a", "b"}): full,
        frozenset({"b"}): drop,
        frozenset({"a"}): full,
    }
    d = analyze_classification_failure(
        ["a", "b"], y, lambda s: table[frozenset(s)], operating_threshold=op_low
    ).to_dict()
    assert d["dropout"]["drop_a"]["missed_disease"]["silent"] == 1

    op_mid = OperatingThreshold(0.26, "fixture", None, 1.0, 1.0, 2, 1)
    drop2 = np.array([0.18, 0.01])
    table[frozenset({"b"})] = drop2
    d2 = analyze_classification_failure(
        ["a", "b"], y, lambda s: table[frozenset(s)], operating_threshold=op_mid
    ).to_dict()
    assert d2["dropout"]["drop_a"]["missed_disease"]["loud"] == 1


# --- planted realistic case: masked logistic model on synthetic embeddings -------------


def _realistic(seed: int = 0):
    emb, y, planted = make_synthetic_binary_multimodal(seed=seed)
    train = stratified_train_mask(y, 0.5, seed=seed + 1000)
    rest = np.flatnonzero(~train)
    val = np.zeros(len(y), dtype=bool)
    val[rest[stratified_train_mask(y[rest], 0.5, seed=seed + 2000)]] = True
    test = ~train & ~val
    f = masked_logistic_predict_proba_fn(emb, y, train)
    p_full = f(frozenset({"echo", "ecg"}))
    op = choose_operating_threshold(y[val], p_full[val])
    report = analyze_classification_failure(
        emb, y[test], lambda present: f(present)[test], operating_threshold=op
    )
    return report.to_dict(), op


def test_realistic_planted_recovers_echo_dominance():
    d, op = _realistic()
    c = d["complementarity"]
    assert c["marginal_value"]["echo"] > c["marginal_value"]["ecg"]
    assert c["per_example_winners"]["echo"] > c["per_example_winners"]["ecg"]
    assert c["per_example_winners"]["ecg"] > 0  # planted ECG-only subset
    assert c["full_brier"] <= min(c["solo_brier"].values()) + 1e-9
    assert d["dropout"]["drop_echo"]["induced_critical"] > 0
    assert (
        d["dropout"]["drop_echo"]["induced_critical"]
        >= d["dropout"]["drop_ecg"]["induced_critical"]
    )
    assert op.threshold != 0.5


def test_report_records_threshold_provenance_and_is_json():
    d, op = _realistic()
    payload = json.loads(json.dumps(d))
    assert payload["task_type"] == "classification"
    assert payload["operating_threshold"]["rule"] == "youden"
    assert payload["operating_threshold"]["threshold"] == pytest.approx(op.threshold, abs=1e-6)
    assert payload["confidence_margin_scale"] == "logit"
    assert payload["complementarity"]["score"] == "brier"
    assert 0 < payload["prevalence"] < 0.5


def test_multiseed_validation_recovers_planted_structure():
    s = validate_planted_classification(seeds=4)
    assert s["echo_more_valuable_frac"] == 1.0
    assert s["ecg_wins_some_frac"] == 1.0
    assert s["drop_echo_induces_more_frac"] == 1.0
    assert s["operating_threshold_range"][1] < 0.5


# --- guards ----------------------------------------------------------------------------


def test_bare_float_threshold_is_refused():
    y, f, _, _ = planted_dropout_case()
    with pytest.raises(TypeError, match="choose_operating_threshold"):
        analyze_classification_failure(["echo", "ecg"], y, f, operating_threshold=0.5)


def test_out_of_range_probabilities_are_refused():
    op = OperatingThreshold(0.2, "fixture", None, 1.0, 1.0, 3, 1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        analyze_classification_failure(
            ["a", "b"],
            [True, False, False],
            lambda s: np.array([1.2, 0.1, 0.1]),
            operating_threshold=op,
        )


def test_requires_two_modalities():
    op = OperatingThreshold(0.2, "fixture", None, 1.0, 1.0, 3, 1)
    with pytest.raises(ValueError, match=">= 2 modalities"):
        analyze_classification_failure(
            ["a"], [True, False, False], lambda s: np.zeros(3), operating_threshold=op
        )
