#!/usr/bin/env python3
"""Compare NEWS2, Gradient Boosting, XGBoost, KNN, and RF on KTAS data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

from scripts.evaluate_ktas_classifiers import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGETS,
    calculate_metrics,
    make_targets,
    prepare_dataset,
    read_csv,
    resolve_path,
)
from src.ml.classifier import RuleBasedNEWS2Classifier  # noqa: E402
from src.protocol.messages import Severity, VitalsReading  # noqa: E402

SUPERVISED_MODELS = ("Gradient Boosting (GB)", "XGBoost", "KNN", "Random Forest (RF)")
NEWS2_VITAL_COLUMNS = ("HR", "Saturation", "SBP", "DBP", "RR", "BT")
NEWS2_SEVERITY_TO_TARGET = {
    Severity.CRITICAL: 0,
    Severity.MODERATE: 1,
    Severity.STABLE: 2,
}


class ProgressReporter:
    def __init__(self, total: int, path: Path) -> None:
        self.total = total
        self.completed = 0
        self.path = path

    def advance(self, description: str) -> None:
        self.completed += 1
        percentage = 100.0 * self.completed / self.total
        self.path.write_text(
            json.dumps(
                {
                    "completed": self.completed,
                    "total": self.total,
                    "percentage": round(percentage, 1),
                    "description": description,
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"Overall progress: {self.completed}/{self.total} "
            f"({percentage:.1f}%) — {description}",
            flush=True,
        )


def map_news2_severity(severity: Severity) -> int:
    return NEWS2_SEVERITY_TO_TARGET[severity]


def make_model(model_name: str, seed: int) -> Any:
    if model_name == "Gradient Boosting (GB)":
        return GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
        )
    if model_name == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            eval_metric="mlogloss",
            objective="multi:softprob",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    if model_name == "KNN":
        return KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=1)
    if model_name == "Random Forest (RF)":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    raise ValueError(f"Unknown supervised model: {model_name}")


def make_pipeline(model: Any, *, scale_numeric: bool = False) -> Pipeline:
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(numeric_steps),
                list(NUMERIC_FEATURES),
            ),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", preprocessing), ("classifier", model)])


def fit_predict_news2(
    X: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, list[dict[str, float]]]:
    predictions = np.empty_like(y)
    fold_metrics: list[dict[str, float]] = []
    rule = RuleBasedNEWS2Classifier()
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    for train_idx, validation_idx in folds:
        train_vitals = imputer.fit_transform(X.iloc[train_idx][list(NEWS2_VITAL_COLUMNS)])
        validation_vitals = imputer.transform(
            X.iloc[validation_idx][list(NEWS2_VITAL_COLUMNS)]
        )
        fold_predictions: list[int] = []
        for values in validation_vitals:
            reading = VitalsReading(
                timestamp=0.0,
                heart_rate=float(values[0]),
                spo2=float(values[1]),
                systolic_bp=float(values[2]),
                diastolic_bp=float(values[3]),
                respiratory_rate=float(values[4]),
                temperature_c=float(values[5]),
                ecg_abnormal=False,
            )
            severity, _ = rule.predict([reading])
            fold_predictions.append(map_news2_severity(severity))
        predicted = np.asarray(fold_predictions, dtype=int)
        predictions[validation_idx] = predicted
        fold_metrics.append(calculate_metrics(y[validation_idx], predicted, "3class", np.arange(3)))
    return predictions, fold_metrics


def run_comparison(
    real_X: pd.DataFrame,
    real_targets: dict[str, np.ndarray],
    folds_count: int,
    seed: int,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], np.ndarray]]:
    total_fits = (
        len(real_targets) * len(SUPERVISED_MODELS) * folds_count + folds_count
    )
    progress = ProgressReporter(total_fits, output_dir / "training_progress.json")
    summary_rows: list[dict[str, Any]] = []
    all_predictions: dict[tuple[str, str, str], np.ndarray] = {}

    for target_name, y in real_targets.items():
        splitter = StratifiedKFold(n_splits=folds_count, shuffle=True, random_state=seed)
        splits = list(splitter.split(real_X, y))
        labels = np.arange(len(TARGETS[target_name]))
        for model_name in SUPERVISED_MODELS:
            fold_metrics: list[dict[str, float]] = []
            predictions = np.empty_like(y)
            for fold_number, (train_idx, validation_idx) in enumerate(splits, start=1):
                train_X = real_X.iloc[train_idx]
                train_y = y[train_idx]

                model = make_model(model_name, seed)
                pipeline = make_pipeline(model, scale_numeric=(model_name == "KNN"))
                fit_params: dict[str, np.ndarray] = {}
                if model_name == "Gradient Boosting (GB)":
                    fit_params["classifier__sample_weight"] = compute_sample_weight(
                        "balanced", train_y
                    )
                pipeline.fit(train_X, train_y, **fit_params)
                predicted = pipeline.predict(real_X.iloc[validation_idx]).astype(int)
                predictions[validation_idx] = predicted
                fold_metrics.append(
                    calculate_metrics(y[validation_idx], predicted, target_name, labels)
                )
                progress.advance(
                    f"{target_name} / {model_name} / fold {fold_number}/{folds_count}"
                )

            all_predictions[(target_name, model_name, "real_only")] = predictions
            summary_rows.append(
                summarize_metrics(
                    target_name,
                    model_name,
                    "real_only",
                    fold_metrics,
                    len(real_X),
                )
            )

    news2_predictions, news2_fold_metrics = fit_predict_news2(
        real_X,
        real_targets["3class"],
        list(
            StratifiedKFold(n_splits=folds_count, shuffle=True, random_state=seed).split(
                real_X, real_targets["3class"]
            )
        ),
    )
    all_predictions[("3class", "NEWS2", "rule_based")] = news2_predictions
    summary_rows.append(
        summarize_metrics(
            "3class",
            "NEWS2",
            "rule_based",
            news2_fold_metrics,
            len(real_X),
        )
    )
    for fold_number in range(1, folds_count + 1):
        progress.advance(f"3class / NEWS2 / rule_based / fold {fold_number}/{folds_count}")

    return pd.DataFrame(summary_rows), all_predictions


def summarize_metrics(
    target_name: str,
    model_name: str,
    mode: str,
    fold_metrics: list[dict[str, float]],
    real_count: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "target": target_name,
        "model": model_name,
        "training_data": mode,
        "real_rows": real_count,
    }
    for metric_name in fold_metrics[0]:
        values = np.asarray([fold[metric_name] for fold in fold_metrics], dtype=float)
        row[f"{metric_name}_mean"] = float(np.nanmean(values))
        row[f"{metric_name}_std"] = float(np.nanstd(values, ddof=1))
    return row


def save_confusion_matrices(
    output_dir: Path,
    real_targets: dict[str, np.ndarray],
    predictions: dict[tuple[str, str, str], np.ndarray],
) -> None:
    models_3class = [
        ("NEWS2", "rule_based"),
        *[(name, "real_only") for name in SUPERVISED_MODELS],
    ]
    models_5class = [(name, "real_only") for name in SUPERVISED_MODELS]
    for target_name, pairs, rows, columns in (
        ("3class", models_3class, 3, 3),
        ("5class", models_5class, 4, 2),
    ):
        figure, axes = plt.subplots(rows, columns, figsize=(16, 15))
        flat_axes = np.asarray(axes).reshape(-1)
        labels = np.arange(len(TARGETS[target_name]))
        for axis, (model_name, mode) in zip(flat_axes, pairs):
            matrix = confusion_matrix(
                real_targets[target_name],
                predictions[(target_name, model_name, mode)],
                labels=labels,
            )
            axis.imshow(matrix, cmap="Blues")
            class_names = TARGETS[target_name]
            axis.set_xticks(labels, class_names, rotation=35, ha="right")
            axis.set_yticks(labels, class_names)
            axis.set_title(f"{model_name} / {mode.replace('_', ' ')}")
            axis.set_xlabel("Predicted class")
            axis.set_ylabel("True KTAS_expert class")
            for row in range(len(labels)):
                for column in range(len(labels)):
                    axis.text(
                        column,
                        row,
                        str(matrix[row, column]),
                        ha="center",
                        va="center",
                        color="white" if matrix[row, column] > matrix.max() / 2 else "black",
                    )
        for axis in flat_axes[len(pairs) :]:
            axis.set_visible(False)
        figure.suptitle(f"{target_name} out-of-fold confusion matrices (real validation only)")
        figure.tight_layout()
        figure.savefig(output_dir / f"confusion_matrices_{target_name}.png", dpi=150)
        plt.close(figure)


def save_confusion_counts(
    output_dir: Path,
    real_targets: dict[str, np.ndarray],
    predictions: dict[tuple[str, str, str], np.ndarray],
) -> None:
    rows: list[dict[str, Any]] = []
    for (target_name, model_name, mode), predicted in predictions.items():
        labels = np.arange(len(TARGETS[target_name]))
        matrix = confusion_matrix(real_targets[target_name], predicted, labels=labels)
        names = TARGETS[target_name]
        for true_index, true_name in enumerate(names):
            for predicted_index, predicted_name in enumerate(names):
                rows.append(
                    {
                        "target": target_name,
                        "model": model_name,
                        "training_data": mode,
                        "true_class": true_name,
                        "predicted_class": predicted_name,
                        "count": int(matrix[true_index, predicted_index]),
                    }
                )
    pd.DataFrame(rows).to_csv(output_dir / "confusion_matrix_counts.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/ktas_ed_triage.csv")
    parser.add_argument("--out", default="results/classifier/requested_models")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2")

    real_X, real_y5 = prepare_dataset(read_csv(resolve_path(args.data)))
    real_targets = make_targets(real_y5)
    for target_name, labels in real_targets.items():
        minimum = int(np.unique(labels, return_counts=True)[1].min())
        if minimum < args.folds:
            parser.error(f"{target_name} has a class with fewer than {args.folds} real rows")

    output_dir = resolve_path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, predictions = run_comparison(
        real_X,
        real_targets,
        args.folds,
        args.seed,
        output_dir,
    )
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    try:
        metrics_table = metrics.to_markdown(index=False)
    except ImportError:
        metrics_table = metrics.to_string(index=False)
    (output_dir / "metrics.md").write_text(metrics_table + "\n")
    save_confusion_matrices(output_dir, real_targets, predictions)
    save_confusion_counts(output_dir, real_targets, predictions)

    report = [
        "# Requested KTAS model comparison",
        "",
        "Five-fold stratified cross-validation; every validation fold contains only real KTAS records.",
        "Training and validation use only the real KTAS CSV. Every real row receives one out-of-fold prediction.",
        "",
        "NEWS2 is reported only for the 3-class target because the rule returns three severity levels, not five KTAS levels. NEWS2 results use fold-local median imputation of its required vitals.",
        "KNN uses the same fold-local imputation and one-hot encoding as other models, with numeric standardization for distance calculation.",
        "",
        "## Accuracy and other metrics",
        "",
        metrics_table,
        "",
        "## Reading the confusion matrices",
        "",
        "Rows are the true KTAS_expert class; columns are the model's predicted class. Diagonal values are correct predictions. Off-diagonal values are errors. A row sum is the number of real validation cases in that true class; recall for that class is its diagonal count divided by that row sum.",
        "For the 3-class matrix, KTAS 1-2 are Critical, KTAS 3 is Urgent, and KTAS 4-5 are Stable. A Critical row predicted as Urgent or Stable is a missed critical case; non-critical rows predicted as Critical are false alarms.",
        "The matrices aggregate out-of-fold predictions, so each real row contributes exactly one prediction per model.",
        "",
        "## Limitations",
        "",
        "This is an experimental comparison, not clinical validation. The real dataset has only 26 KTAS 1 examples, so its five-class recall estimate is especially uncertain. The simplified NEWS2 implementation is a project baseline, not a certified NEWS2 clinical implementation.",
        "",
    ]
    (output_dir / "comparison.md").write_text("\n".join(report))
    print("\nAccuracy / macro-F1:")
    print(
        metrics[
            [
                "target",
                "model",
                "training_data",
                "accuracy_mean",
                "accuracy_std",
                "macro_f1_mean",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved requested model comparison to {output_dir}")


if __name__ == "__main__":
    main()
