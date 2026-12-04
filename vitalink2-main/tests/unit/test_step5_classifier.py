"""Unit tests for Step 5 synthetic vitals generator and criticality classifiers."""

from __future__ import annotations

import numpy as np

from src.ml.classifier import (
    CriticalityClassifier,
    RuleBasedNEWS2Classifier,
    apply_conservative_rule,
    evaluate_classifier,
)
from src.ml.vitals_gen import generate_labelled_vitals_dataset, generate_vitals_window
from src.protocol.messages import ConditionClass, Severity


def test_vitals_generator_determinism_and_ranges() -> None:
    rng1 = np.random.default_rng(77)
    rng2 = np.random.default_rng(77)
    w1 = generate_vitals_window(Severity.CRITICAL, ConditionClass.CARDIAC, rng1, trend="worsening")
    w2 = generate_vitals_window(Severity.CRITICAL, ConditionClass.CARDIAC, rng2, trend="worsening")
    assert w1 == w2
    assert len(w1) == 6


def test_rule_based_and_ml_classifiers_critical_recall() -> None:
    rng = np.random.default_rng(1234)
    windows, y_true, _ = generate_labelled_vitals_dataset(400, rng)

    rule_clf = RuleBasedNEWS2Classifier()
    rule_preds = [rule_clf.predict(w)[0] for w in windows]
    rule_metrics = evaluate_classifier(y_true, rule_preds)
    assert rule_metrics["critical_recall"] >= 0.75
    # The rule baseline over-triages the synthetic MODERATE class to CRITICAL (its score bands put
    # many synthetic MODERATE vitals at NEWS2 >= 7). Fractional vitals used to fall into gaps between
    # bands and score 0, which hid part of that over-triage and made macro-F1 look like ~0.66.
    # With the gaps fixed it is ~0.60 on this dataset, so the bound is 0.55 rather than 0.65.
    assert rule_metrics["macro_f1"] >= 0.55

    rf_clf = CriticalityClassifier(model_type="rf", seed=42, n_train_samples=1200)
    rf_preds = []
    for w in windows:
        sev, conf = rf_clf.predict(w)
        assert 0.0 <= conf <= 1.0
        rf_preds.append(sev)
    rf_metrics = evaluate_classifier(y_true, rf_preds)
    assert rf_metrics["critical_recall"] >= 0.90
    assert rf_metrics["macro_f1"] >= 0.85

    gb_clf = CriticalityClassifier(model_type="gb", seed=42, n_train_samples=800)
    gb_preds = [gb_clf.predict(w)[0] for w in windows]
    gb_metrics = evaluate_classifier(y_true, gb_preds)
    assert gb_metrics["critical_recall"] >= 0.85


def test_conservative_low_confidence_rule() -> None:
    assert apply_conservative_rule(Severity.STABLE, 0.55, 0.6) == Severity.MODERATE
    assert apply_conservative_rule(Severity.MODERATE, 0.59, 0.6) == Severity.CRITICAL
    assert apply_conservative_rule(Severity.CRITICAL, 0.40, 0.6) == Severity.CRITICAL
    assert apply_conservative_rule(Severity.STABLE, 0.60, 0.6) == Severity.STABLE
