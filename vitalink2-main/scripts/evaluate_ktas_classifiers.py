#!/usr/bin/env python3
"""Compare KTAS classifiers using real-only cross-validation."""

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
from sklearn.base import clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, learning_curve  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402

from src.ml.classifier import RuleBasedNEWS2Classifier  # noqa: E402
from src.protocol.messages import Severity, VitalsReading  # noqa: E402

TARGET_COLUMN = "KTAS_expert"
NUMERIC_FEATURES = (
    "Age",
    "NRS_pain",
    "SBP",
    "DBP",
    "HR",
    "RR",
    "BT",
    "Saturation",
)
CATEGORICAL_FEATURES = (
    "Sex",
    "Arrival mode",
    "Injury",
    "Mental",
    "Pain",
)
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
AMBULANCE_AVAILABLE_FEATURES = (
    "Sex",
    "Age",
    "SBP",
    "DBP",
    "HR",
    "RR",
    "BT",
    "Saturation",
)
REQUIRED_MONITOR_FEATURES = (
    "SBP",
    "DBP",
    "HR",
    "RR",
    "BT",
    "Saturation",
)
LEAKAGE_COLUMNS = (
    "Diagnosis in ED",
    "Disposition",
    "Length of stay_min",
    "KTAS duration_min",
    "mistriage",
    "Error_group",
    "KTAS_RN",
)
PLACEHOLDERS = ("??", "#BOÞ!", "#BOÞ", "")
VALID_RANGES = {
    "Age": (0.0, 120.0),
    "NRS_pain": (0.0, 10.0),
    "SBP": (40.0, 300.0),
    "DBP": (20.0, 200.0),
    "HR": (20.0, 250.0),
    "RR": (3.0, 70.0),
    "BT": (30.0, 43.0),
    "Saturation": (50.0, 100.0),
}
TARGETS = {
    "5class": ("KTAS 1", "KTAS 2", "KTAS 3", "KTAS 4", "KTAS 5"),
    "3class": ("Critical", "Moderate", "Stable"),
}
NEWS2_VITAL_COLUMNS = ("HR", "Saturation", "SBP", "DBP", "RR", "BT")
NEWS2_SEVERITY_TO_TARGET = {
    Severity.CRITICAL: 0,
    Severity.MODERATE: 1,
    Severity.STABLE: 2,
}


def select_feature_columns(raw: pd.DataFrame, feature_set: str) -> tuple[str, ...]:
    if feature_set == "all":
        return FEATURE_COLUMNS
    if feature_set != "ambulance_available":
        raise ValueError(f"Unknown KTAS feature set {feature_set!r}")
    missing = sorted(set(REQUIRED_MONITOR_FEATURES) - set(raw.columns))
    if missing:
        raise ValueError(
            "KTAS monitor feature set is missing required vital columns: "
            + ", ".join(missing)
        )
    return tuple(
        column
        for column in AMBULANCE_AVAILABLE_FEATURES
        if column in raw.columns or column not in {"Age", "Sex"}
    )
class ProgressReporter:
    def __init__(self, total: int, progress_file: Path) -> None:
        self.total = total
        self.completed = 0
        self.progress_file = progress_file

    def advance(self, units: int, description: str) -> None:
        self.completed += units
        percentage = 100.0 * self.completed / self.total
        state = {
            "completed": self.completed,
            "total": self.total,
            "percentage": round(percentage, 1),
            "description": description,
        }
        self.progress_file.write_text(json.dumps(state, indent=2) + "\n")
        print(
            f"Overall progress: {self.completed}/{self.total} "
            f"({percentage:.1f}%) — {description}",
            flush=True,
        )


def resolve_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    errors: list[UnicodeDecodeError] = []
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            frame = pd.read_csv(path, sep=None, engine="python", encoding=encoding, dtype=str)
            frame.columns = [str(column).strip() for column in frame.columns]
            return frame
        except UnicodeDecodeError as exc:
            errors.append(exc)
    raise ValueError(f"Could not decode {path} as UTF-8, cp1252, or latin-1") from errors[-1]


def prepare_dataset(
    raw: pd.DataFrame,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Clean one KTAS table and return only approved features and KTAS_expert labels."""
    frame = raw.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    required = set(feature_columns) | {TARGET_COLUMN}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required KTAS columns: {', '.join(missing)}")

    features = pd.DataFrame(index=frame.index)
    for column in NUMERIC_FEATURES:
        if column not in feature_columns:
            continue
        values = frame[column].astype("string").str.strip()
        values = values.replace(PLACEHOLDERS, pd.NA).str.replace(",", ".", regex=False)
        numeric = pd.to_numeric(values, errors="coerce")
        lower, upper = VALID_RANGES[column]
        features[column] = numeric.where(numeric.between(lower, upper))

    for column in CATEGORICAL_FEATURES:
        if column not in feature_columns:
            continue
        values = frame[column].astype("string").str.strip().replace(PLACEHOLDERS, pd.NA)
        features[column] = values.astype(object).where(values.notna(), np.nan)

    target_values = frame[TARGET_COLUMN].astype("string").str.strip()
    target_values = target_values.replace(PLACEHOLDERS, pd.NA)
    target = pd.to_numeric(target_values, errors="coerce")
    valid_target = target.between(1, 5) & target.mod(1).eq(0)
    features = features.loc[valid_target, list(feature_columns)].reset_index(drop=True)
    y5 = target.loc[valid_target].astype(int).to_numpy() - 1
    return features, y5


def make_targets(y5: np.ndarray) -> dict[str, np.ndarray]:
    y3 = np.where(y5 <= 1, 0, np.where(y5 == 2, 1, 2)).astype(int)
    return {"5class": y5.astype(int), "3class": y3}


def class_counts(y5: np.ndarray) -> pd.DataFrame:
    counts: list[dict[str, Any]] = []
    for target_name, labels in make_targets(y5).items():
        names = TARGETS[target_name]
        for label in range(len(names)):
            counts.append(
                {
                    "target": target_name,
                    "class": names[label],
                    "count": int(np.count_nonzero(labels == label)),
                }
            )
    return pd.DataFrame(counts)


def make_preprocessor(feature_columns: tuple[str, ...] = FEATURE_COLUMNS) -> ColumnTransformer:
    numeric_features = [column for column in NUMERIC_FEATURES if column in feature_columns]
    categorical_features = [
        column for column in CATEGORICAL_FEATURES if column in feature_columns
    ]
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_features:
        transformers.append(("numeric", numeric, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical, categorical_features))
    return ColumnTransformer(transformers, remainder="drop")


def make_models(seed: int) -> dict[str, Any]:
    try:
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError(
            "The KTAS comparison needs LightGBM and XGBoost. "
            "Install project dependencies with `pip install -r requirements.txt`."
        ) from exc

    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            eval_metric="mlogloss",
            objective="multi:softprob",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        ),
    }


def make_pipeline(
    model: Any,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(feature_columns)),
            ("classifier", clone(model)),
        ]
    )


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_name: str,
    labels: np.ndarray,
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")
        ),
    }
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for index, recall in enumerate(recalls):
        metrics[f"recall_{TARGETS[target_name][index]}"] = float(recall)
    if target_name == "5class":
        metrics["accuracy_within_one_level"] = float(
            np.mean(np.abs(y_true - y_pred) <= 1)
        )
    return metrics


def evaluate_models(
    X: pd.DataFrame,
    targets: dict[str, np.ndarray],
    models: dict[str, Any],
    folds: int,
    seed: int,
    progress: ProgressReporter,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    summary_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    oof_predictions: dict[tuple[str, str], np.ndarray] = {}

    for target_name, y in targets.items():
        labels = np.arange(len(TARGETS[target_name]))
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y))
        for model_name, model in models.items():
            print(f"Cross-validation: {target_name}, {model_name}, real-only", flush=True)
            predictions = np.empty_like(y)
            fold_metrics: list[dict[str, float]] = []
            for fold, (train_indices, validation_indices) in enumerate(splits, start=1):
                estimator = make_pipeline(model, feature_columns)
                estimator.fit(X.iloc[train_indices], y[train_indices])
                predicted = estimator.predict(X.iloc[validation_indices]).astype(int)
                predictions[validation_indices] = predicted
                metrics = calculate_metrics(
                    y[validation_indices], predicted, target_name, labels
                )
                fold_metrics.append(metrics)
                progress.advance(
                    1,
                    f"CV {target_name} / {model_name} / fold {fold}/{folds}",
                )
                fold_rows.append(
                    {
                        "target": target_name,
                        "model": model_name,
                        "training_data": "real_only",
                        "fold": fold,
                        **metrics,
                    }
                )

            oof_predictions[(target_name, model_name)] = predictions
            metric_names = fold_metrics[0].keys()
            row: dict[str, Any] = {
                "target": target_name,
                "model": model_name,
                "training_data": "real_only",
                "real_rows": len(X),
            }
            for metric_name in metric_names:
                values = np.asarray([fold[metric_name] for fold in fold_metrics])
                row[f"{metric_name}_mean"] = float(np.nanmean(values))
                row[f"{metric_name}_std"] = float(np.nanstd(values, ddof=1))
            summary_rows.append(row)

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(fold_rows),
        oof_predictions,
    )


def evaluate_three_class_baselines(
    X: pd.DataFrame,
    y: np.ndarray,
    folds: int,
    seed: int,
    feature_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Compare the unchanged vitals-only XGBoost with majority and NEWS2 baselines."""
    split_indices = list(
        StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y)
    )
    xgb_model = make_models(seed)["XGBoost"]
    predictions: dict[str, np.ndarray] = {
        "XGBoost (vitals-only)": np.empty_like(y),
        "Majority class": np.empty_like(y),
        "NEWS2 (six vitals)": np.empty_like(y),
    }
    fold_metrics: dict[str, list[dict[str, float]]] = {
        model_name: [] for model_name in predictions
    }
    news2_rule = RuleBasedNEWS2Classifier()

    for fold_number, (train_indices, validation_indices) in enumerate(split_indices, start=1):
        xgb_pipeline = make_pipeline(xgb_model, feature_columns)
        xgb_pipeline.fit(X.iloc[train_indices], y[train_indices])
        xgb_predicted = xgb_pipeline.predict(X.iloc[validation_indices]).astype(int)
        predictions["XGBoost (vitals-only)"][validation_indices] = xgb_predicted
        fold_metrics["XGBoost (vitals-only)"].append(
            calculate_metrics(y[validation_indices], xgb_predicted, "3class", np.arange(3))
        )

        majority = DummyClassifier(strategy="most_frequent")
        train_placeholder = np.zeros((len(train_indices), 1))
        validation_placeholder = np.zeros((len(validation_indices), 1))
        majority.fit(train_placeholder, y[train_indices])
        majority_predicted = majority.predict(validation_placeholder).astype(int)
        predictions["Majority class"][validation_indices] = majority_predicted
        fold_metrics["Majority class"].append(
            calculate_metrics(y[validation_indices], majority_predicted, "3class", np.arange(3))
        )

        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        train_vitals = imputer.fit_transform(
            X.iloc[train_indices][list(NEWS2_VITAL_COLUMNS)]
        )
        validation_vitals = imputer.transform(
            X.iloc[validation_indices][list(NEWS2_VITAL_COLUMNS)]
        )
        news2_predicted = np.asarray(
            [
                NEWS2_SEVERITY_TO_TARGET[
                    news2_rule.predict(
                        [
                            VitalsReading(
                                timestamp=0.0,
                                heart_rate=float(values[0]),
                                spo2=float(values[1]),
                                systolic_bp=float(values[2]),
                                diastolic_bp=float(values[3]),
                                respiratory_rate=float(values[4]),
                                temperature_c=float(values[5]),
                                ecg_abnormal=False,
                            )
                        ]
                    )[0]
                ]
                for values in validation_vitals
            ],
            dtype=int,
        )
        predictions["NEWS2 (six vitals)"][validation_indices] = news2_predicted
        fold_metrics["NEWS2 (six vitals)"].append(
            calculate_metrics(y[validation_indices], news2_predicted, "3class", np.arange(3))
        )
        print(
            f"Baseline comparison: fold {fold_number}/{folds}",
            flush=True,
        )

    rows: list[dict[str, Any]] = []
    for model_name, predicted in predictions.items():
        metrics = fold_metrics[model_name]
        critical_total = int(np.count_nonzero(y == 0))
        critical_correct = int(np.count_nonzero((y == 0) & (predicted == 0)))
        row: dict[str, Any] = {
            "target": "3class",
            "model": model_name,
            "real_rows": len(X),
            "input_features": (
                ", ".join(feature_columns)
                if model_name == "XGBoost (vitals-only)"
                else (
                    ", ".join(NEWS2_VITAL_COLUMNS)
                    if model_name == "NEWS2 (six vitals)"
                    else "none (most-frequent class)"
                )
            ),
            "critical_correct_oof": critical_correct,
            "critical_total_oof": critical_total,
            "critical_recall_oof": critical_correct / critical_total,
        }
        for metric_name in ("accuracy", "macro_f1", "recall_Critical"):
            values = np.asarray([fold[metric_name] for fold in metrics], dtype=float)
            row[f"{metric_name}_mean"] = float(np.mean(values))
            row[f"{metric_name}_std"] = float(np.std(values, ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def run_learning_curves(
    X: pd.DataFrame,
    targets: dict[str, np.ndarray],
    models: dict[str, Any],
    folds: int,
    seed: int,
    progress: ProgressReporter,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    results: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    train_sizes = np.linspace(0.2, 1.0, 5)
    for target_name, y in targets.items():
        labels = np.arange(len(TARGETS[target_name]))
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        scorers = {
            "macro_f1": make_scorer(
                f1_score,
                labels=labels,
                average="macro",
                zero_division=0,
            ),
            "accuracy": make_scorer(accuracy_score),
        }
        for model_name, model in models.items():
            estimator = make_pipeline(model, feature_columns)
            for metric_name, scorer in scorers.items():
                print(
                    f"Learning curve: {target_name}, {model_name}, {metric_name}",
                    flush=True,
                )
                sizes, train_scores, validation_scores = learning_curve(
                    estimator,
                    X,
                    y,
                    cv=cv,
                    scoring=scorer,
                    train_sizes=train_sizes,
                    n_jobs=2,
                    verbose=1,
                )
                results[(target_name, model_name, metric_name)] = (
                    sizes,
                    train_scores,
                    validation_scores,
                )
                progress.advance(
                    folds * len(train_sizes),
                    f"learning curve {target_name} / {model_name} / {metric_name}",
                )
    return results


def save_confusion_matrices(
    output_dir: Path,
    targets: dict[str, np.ndarray],
    predictions: dict[tuple[str, str], np.ndarray],
) -> None:
    model_names = ("Dummy", "Random Forest", "LightGBM", "XGBoost")
    for target_name, y in targets.items():
        labels = np.arange(len(TARGETS[target_name]))
        figure, axes = plt.subplots(2, 2, figsize=(12, 10))
        for axis, model_name in zip(axes.flat, model_names):
            pred = predictions[(target_name, model_name)]
            matrix = confusion_matrix(y, pred, labels=labels)
            axis.imshow(matrix, cmap="Blues")
            names = TARGETS[target_name]
            axis.set_xticks(labels, names, rotation=35, ha="right")
            axis.set_yticks(labels, names)
            axis.set_title(model_name)
            axis.set_xlabel("Predicted")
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
        figure.suptitle(f"{target_name}: real-only validation")
        figure.tight_layout()
        figure.savefig(output_dir / f"confusion_matrices_{target_name}_real_only.png", dpi=150)
        plt.close(figure)


def save_learning_curves(
    output_dir: Path,
    curve_results: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    model_names = ("Dummy", "Random Forest", "LightGBM", "XGBoost")
    for target_name in TARGETS:
        figure, axes = plt.subplots(4, 2, figsize=(13, 16), sharey=True)
        for row, model_name in enumerate(model_names):
            for column, metric_name in enumerate(("macro_f1", "accuracy")):
                axis = axes[row, column]
                sizes, train_scores, validation_scores = curve_results[
                    (target_name, model_name, metric_name)
                ]
                axis.plot(sizes, train_scores.mean(axis=1), marker="o", label="train (real)")
                axis.plot(
                    sizes,
                    validation_scores.mean(axis=1),
                    marker="o",
                    label="validation (real)",
                )
                axis.set_title(f"{model_name} — {metric_name}")
                axis.set_xlabel("Real training samples")
                axis.set_ylabel("Score")
                axis.set_ylim(0, 1.02)
                axis.grid(alpha=0.25)
                axis.legend()
        figure.suptitle(f"{target_name} learning curves (real-only training and validation)", y=1.002)
        figure.tight_layout()
        figure.savefig(output_dir / f"learning_curves_{target_name}.png", dpi=150)
        plt.close(figure)


def curve_conclusion(
    curve_results: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> list[str]:
    lines: list[str] = []
    for target_name in TARGETS:
        lines.append(f"### {target_name}")
        for model_name in ("Dummy", "Random Forest", "LightGBM", "XGBoost"):
            _, train_scores, validation_scores = curve_results[
                (target_name, model_name, "macro_f1")
            ]
            train_end = float(train_scores[-1].mean())
            validation_start = float(validation_scores[0].mean())
            validation_end = float(validation_scores[-1].mean())
            last_step = float(validation_scores[-1].mean() - validation_scores[-2].mean())
            gap = train_end - validation_end
            if gap >= 0.10:
                conclusion = "large train/validation gap: overfitting is plausible; regularization or more real data may help."
            elif last_step >= 0.01 and validation_end > validation_start:
                conclusion = "validation macro-F1 is still rising at the largest training size; more real data may help."
            else:
                conclusion = "validation macro-F1 is comparatively flat near the largest training size; feature/model improvements may matter more than adding data alone."
            lines.append(
                f"- **{model_name}:** train macro-F1={train_end:.3f}, "
                f"validation macro-F1={validation_end:.3f} "
                f"(first-size validation={validation_start:.3f}); {conclusion}"
            )
        lines.append("")
    return lines


def format_metrics_table(metrics: pd.DataFrame) -> str:
    try:
        return metrics.to_markdown(index=False)
    except ImportError:
        return metrics.to_string(index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/ktas_ed_triage.csv")
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--feature-set",
        choices=("all", "ambulance_available"),
        default="all",
        help=(
            "'all' reproduces the existing 13-feature evaluation; "
            "'ambulance_available' uses age/sex when present and monitor vitals only."
        ),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help="Evaluate XGBoost, majority-class, and NEWS2 on the same monitor-only 3-class folds.",
    )
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2")

    raw = read_csv(resolve_path(args.data))
    feature_columns = select_feature_columns(raw, args.feature_set)
    real_X, real_y5 = prepare_dataset(raw, feature_columns)
    targets = make_targets(real_y5)
    counts = class_counts(real_y5)
    print("Real KTAS_expert class counts:")
    print(counts[counts["target"] == "5class"].to_string(index=False))
    print("\nReal 3-class counts:")
    print(counts[counts["target"] == "3class"].to_string(index=False))
    print(f"\nReal records: {len(real_X)}; features: {', '.join(feature_columns)}")
    ktas1_count = int(np.count_nonzero(real_y5 == 0))
    if ktas1_count < args.folds * 10:
        print(
            f"WARNING: KTAS 1 has only {ktas1_count} real rows; "
            "per-class recall will be noisy in stratified CV."
        )
    for target_name, labels in targets.items():
        minimum = int(np.unique(labels, return_counts=True)[1].min())
        if minimum < args.folds:
            parser.error(
                f"{target_name} has a class with only {minimum} real rows; "
                f"cannot run {args.folds}-fold stratified CV."
            )

    default_out = (
        "results/classifier/ktas_vitals_only"
        if args.feature_set == "ambulance_available"
        else "results/classifier/ktas_experiment"
    )
    output_dir = resolve_path(args.out or default_out)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output_dir / "class_counts_real.csv", index=False)

    if args.baselines_only:
        if args.feature_set != "ambulance_available":
            parser.error("--baselines-only requires --feature-set ambulance_available")
        baseline_metrics = evaluate_three_class_baselines(
            real_X,
            targets["3class"],
            args.folds,
            args.seed,
            feature_columns,
        )
        baseline_metrics.to_csv(output_dir / "baseline_metrics_3class.csv", index=False)
        critical_total = int(np.count_nonzero(targets["3class"] == 0))
        baseline_report = [
            "# KTAS vitals-only 3-class baselines",
            "",
            "Five-fold stratified cross-validation with seed 42. Each row uses the same held-out split.",
            "XGBoost uses the unchanged ambulance-available feature set; NEWS2 uses only six monitor vital signs with fold-local median imputation; the majority baseline predicts the training-fold majority class.",
            "",
            format_metrics_table(baseline_metrics),
            "",
            f"Critical recall includes the pooled out-of-fold count (`critical_correct_oof / critical_total_oof`); KTAS 1–2 form the CRITICAL class, with {critical_total} critical cases in this dataset.",
            "",
            "The approximately 62% figure reported elsewhere is a five-class model using the full 13-feature triage set: Sex, Age, Arrival mode, Injury, Mental, Pain, SBP, DBP, HR, RR, BT, Saturation, and NRS_pain. It is not directly comparable to the three-class ambulance-available result here, which uses Sex, Age, and the six monitor vitals.",
            "",
            "The simulation classifier remains synthetic-trained. KTAS vitals feed the simulation; the KTAS classifier is evaluated separately.",
            "",
        ]
        (output_dir / "baseline_comparison.md").write_text(
            "\n".join(baseline_report),
            encoding="utf-8",
        )
        print(baseline_metrics.to_string(index=False))
        print(f"\nSaved baseline metrics and report to {output_dir}")
        return

    models = make_models(args.seed)
    learning_curve_fit_count = args.folds * len(np.linspace(0.2, 1.0, 5))
    total_fits = (
        args.folds * len(targets) * len(models)
        + learning_curve_fit_count * len(targets) * len(models) * 2
    )
    progress = ProgressReporter(total_fits, output_dir / "training_progress.json")
    progress.advance(0, "starting")
    metrics, fold_metrics, predictions = evaluate_models(
        real_X,
        targets,
        models,
        args.folds,
        args.seed,
        progress,
        feature_columns,
    )
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    (output_dir / "metrics.md").write_text(format_metrics_table(metrics) + "\n")

    curves = run_learning_curves(
        real_X,
        targets,
        models,
        args.folds,
        args.seed,
        progress,
        feature_columns,
    )
    save_confusion_matrices(output_dir, targets, predictions)
    save_learning_curves(output_dir, curves)

    report_lines = [
        "# KTAS classifier comparison",
        "",
        "This is an experimental comparison, not clinical validation.",
        "",
        "## Data handling",
        "",
        f"- Target: `{TARGET_COLUMN}` only; `{', '.join(LEAKAGE_COLUMNS)}` and free-text `Chief_complain` are excluded.",
        f"- Feature set `{args.feature_set}`: {', '.join(feature_columns)}.",
        (
            "- The `ambulance_available` evaluation excludes arrival mode, injury, mental status, "
            "pain/NRS, chief complaint, nurse KTAS_RN, and all post-triage fields."
            if args.feature_set == "ambulance_available"
            else "- This full evaluation includes triage-context inputs that an ambulance monitor does not provide."
        ),
        "- Severity mapping for simulation: KTAS 1–2 CRITICAL, 3 MODERATE, 4–5 STABLE (ASSUMPTION, VERIFY).",
        "- Real-only 5-fold stratified cross-validation; each validation fold contains held-out real KTAS rows.",
        "- Numeric missing values are median-imputed and categorical values are most-frequent-imputed inside each fold's preprocessing pipeline.",
        "",
        f"## Results ({args.folds}-fold stratified CV)",
        "",
        format_metrics_table(metrics),
        "",
        "The table reports fold mean and standard deviation. Per-class recall, accuracy, macro-F1, quadratic weighted kappa, and five-class accuracy within one level are included.",
        "",
        "## Learning-curve interpretation",
        "",
        "Curves use the real KTAS dataset for both training and validation; each training size is a subset of the real training fold.",
        "",
        *curve_conclusion(curves),
        "## Use in the allocator",
        "",
        "These metrics alone are not sufficient to select a clinically usable allocator model. The real dataset is small and KTAS 1 has limited support. Any allocator integration should remain an explicitly experimental simulation setting until independently validated by qualified clinical reviewers on representative real data.",
        "",
    ]
    (output_dir / "conclusion.md").write_text("\n".join(report_lines))
    progress.advance(0, "complete")
    print("\nResults:")
    print(metrics.to_string(index=False))
    print(f"\nSaved metrics, fold results, counts, plots, and report to {output_dir}")


if __name__ == "__main__":
    main()
