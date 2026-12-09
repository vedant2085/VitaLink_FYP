#!/usr/bin/env python
"""Train and evaluate criticality classifiers on the open Korean ED triage (KTAS) dataset.

Usage (from the repository root):
    python scripts/train_real_classifier.py --data path/to/archive.zip

Compares: NEWS2-style rule baseline vs Random Forest vs Gradient Boosting, using
5-fold stratified cross-validation (pooled out-of-fold predictions).

Label mapping (ASSUMPTION, VERIFY clinically): KTAS 1-2 -> CRITICAL, 3 -> MODERATE, 4-5 -> STABLE.
The dataset is real ED triage data from Korea. It is NOT ambulance data and makes no clinical claims.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

from src.ml.classifier import (  # noqa: E402
    RuleBasedNEWS2Classifier,
    apply_conservative_rule,
    evaluate_classifier,
    extract_vitals_features,
)
from src.protocol.messages import Severity, VitalsReading  # noqa: E402

ORDER = (Severity.STABLE, Severity.MODERATE, Severity.CRITICAL)

# normalised column name -> our feature name
VITAL_ALIASES = {
    "heart_rate": ("hr", "heartrate", "pulse"),
    "spo2": ("saturation", "spo2", "o2sat", "oxygensaturation"),
    "systolic_bp": ("sbp", "systolicbp"),
    "diastolic_bp": ("dbp", "diastolicbp"),
    "respiratory_rate": ("rr", "respiratoryrate", "resprate"),
    "temperature_c": ("bt", "temperature", "bodytemperature", "temp"),
}
LABEL_ALIASES = ("ktasexpert",)

# physiologically plausible ranges; anything outside is treated as missing
PLAUSIBLE = {
    "heart_rate": (20.0, 250.0),
    "spo2": (50.0, 100.0),
    "systolic_bp": (40.0, 300.0),
    "diastolic_bp": (20.0, 200.0),
    "respiratory_rate": (3.0, 70.0),
    "temperature_c": (30.0, 43.0),
}


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError("Could not decode file")


def parse_table(text: str) -> pd.DataFrame:
    first = text.splitlines()[0]
    counts = {";": first.count(";"), ",": first.count(","), "\t": first.count("\t")}
    sep = max(counts, key=counts.get)
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str)


def has_needed_columns(df: pd.DataFrame) -> bool:
    cols = {norm(c) for c in df.columns}
    vitals_ok = all(any(a in cols for a in aliases) for aliases in VITAL_ALIASES.values())
    return vitals_ok and any(a in cols for a in LABEL_ALIASES)


def load_dataset(path: Path) -> pd.DataFrame:
    candidates: list[tuple[str, bytes]] = []
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.lower().endswith((".csv", ".tsv", ".txt")) and "__MACOSX" not in n:
                    candidates.append((n, z.read(n)))
    elif path.is_dir():
        for p in path.rglob("*"):
            if p.suffix.lower() in (".csv", ".tsv", ".txt"):
                candidates.append((p.name, p.read_bytes()))
    else:
        candidates.append((path.name, path.read_bytes()))
    if not candidates:
        sys.exit(f"No CSV file found in {path}")
    for name, raw in candidates:
        try:
            df = parse_table(decode(raw))
        except Exception:
            continue
        if has_needed_columns(df):
            print(f"Using file: {name} ({len(df)} rows)")
            return df
    sys.exit(
        "Could not find a file with vitals (HR, RR, SBP, DBP, BT, Saturation) and a KTAS label column. "
        "Print the column names of your CSV and adjust VITAL_ALIASES / LABEL_ALIASES."
    )


def build_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    colmap = {norm(c): c for c in raw.columns}

    def pick(aliases: tuple[str, ...]) -> str | None:
        for a in aliases:
            if a in colmap:
                return colmap[a]
        return None

    data = {}
    for feat, aliases in VITAL_ALIASES.items():
        col = pick(aliases)
        s = raw[col].astype(str).str.replace(",", ".", regex=False)
        data[feat] = pd.to_numeric(s, errors="coerce")  # '??' and similar become NaN
    df = pd.DataFrame(data)

    label_col = pick(LABEL_ALIASES)
    if label_col is None:
        raise ValueError("KTAS training requires the ground-truth KTAS_expert target column")
    print(f"Label column: {label_col}")
    ktas = pd.to_numeric(raw[label_col].astype(str), errors="coerce")
    keep = ktas.between(1, 5)
    df, ktas = df[keep].reset_index(drop=True), ktas[keep].reset_index(drop=True)

    for feat, (lo, hi) in PLAUSIBLE.items():
        df.loc[(df[feat] < lo) | (df[feat] > hi), feat] = np.nan

    print("\nMissing values per vital (after cleaning):")
    print(df.isna().sum().to_string())
    medians = df.median()
    df = df.fillna(medians)  # ASSUMPTION: median imputation on the full data (minor leakage, documented)

    sev = np.where(ktas <= 2, 2, np.where(ktas == 3, 1, 0))  # index into ORDER
    return df, sev.astype(int), medians


def to_windows(df: pd.DataFrame) -> list[list[VitalsReading]]:
    windows = []
    for row in df.itertuples(index=False):
        windows.append(
            [
                VitalsReading(
                    timestamp=0.0,
                    heart_rate=float(row.heart_rate),
                    spo2=float(row.spo2),
                    systolic_bp=float(row.systolic_bp),
                    diastolic_bp=float(row.diastolic_bp),
                    respiratory_rate=float(row.respiratory_rate),
                    temperature_c=float(row.temperature_c),
                    ecg_abnormal=False,
                )
            ]
        )
    return windows


def make_models(seed: int) -> dict[str, object]:
    return {
        "RF": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "GB": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed
        ),
    }


def bootstrap_ci(y_true, y_pred, metric: str, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = [ORDER[i] for i in y_true[idx]]
        yp = [ORDER[i] for i in y_pred[idx]]
        vals.append(evaluate_classifier(yt, yp)[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to the downloaded zip, csv, or folder")
    ap.add_argument("--out", default="results/classifier")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conf-threshold", type=float, default=0.6)
    args = ap.parse_args()

    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "models").mkdir(exist_ok=True)

    raw = load_dataset(Path(args.data))
    df, y, medians = build_frame(raw)
    counts = np.bincount(y, minlength=3)
    print(f"\nClass counts  STABLE={counts[0]}  MODERATE={counts[1]}  CRITICAL={counts[2]}  total={len(y)}")
    if counts.min() < 2:
        sys.exit("A class has fewer than 2 samples; cannot cross-validate. Check the label mapping.")

    windows = to_windows(df)
    X = np.vstack([extract_vitals_features(w) for w in windows])

    n_splits = int(min(args.folds, counts.min()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)

    preds: dict[str, np.ndarray] = {}
    confs: dict[str, np.ndarray] = {}

    # NEWS2 baseline: needs no training
    news2 = RuleBasedNEWS2Classifier()
    n_out = [news2.predict(w) for w in windows]
    preds["NEWS2"] = np.array([ORDER.index(s) for s, _ in n_out])
    confs["NEWS2"] = np.array([c for _, c in n_out])

    # ML models: pooled out-of-fold predictions
    for name in ("RF", "GB"):
        oof_pred = np.zeros(len(y), dtype=int)
        oof_conf = np.zeros(len(y))
        for train_idx, test_idx in skf.split(X, y):
            model = make_models(args.seed)[name]
            sw = compute_sample_weight("balanced", y[train_idx])
            if name == "GB":
                model.fit(X[train_idx], y[train_idx], sample_weight=sw)
            else:
                model.fit(X[train_idx], y[train_idx])
            probs = model.predict_proba(X[test_idx])
            classes = list(model.classes_)
            full = np.zeros((len(test_idx), 3))
            for j, c in enumerate(classes):
                full[:, c] = probs[:, j]
            oof_pred[test_idx] = full.argmax(axis=1)
            oof_conf[test_idx] = full.max(axis=1)
        preds[name], confs[name] = oof_pred, oof_conf

    # Metrics
    rng = np.random.default_rng(args.seed)
    rows = []
    y_sev = [ORDER[i] for i in y]
    for name in ("NEWS2", "RF", "GB"):
        p_sev = [ORDER[i] for i in preds[name]]
        m = evaluate_classifier(y_sev, p_sev)
        f1_lo, f1_hi = bootstrap_ci(y, preds[name], "macro_f1", 500, rng)
        rec_lo, rec_hi = bootstrap_ci(y, preds[name], "critical_recall", 500, rng)

        # Conservative rule (P4): escalate one level when confidence < threshold
        cons = [
            apply_conservative_rule(s, float(c), args.conf_threshold)
            for s, c in zip(p_sev, confs[name])
        ]
        mc = evaluate_classifier(y_sev, cons)
        escalated = float(np.mean([a != b for a, b in zip(p_sev, cons)]))
        rows.append(
            {
                "model": name,
                "macro_f1": round(m["macro_f1"], 3),
                "macro_f1_ci95": f"{f1_lo:.3f}-{f1_hi:.3f}",
                "critical_recall": round(m["critical_recall"], 3),
                "critical_recall_ci95": f"{rec_lo:.3f}-{rec_hi:.3f}",
                "moderate_recall": round(m["moderate_recall"], 3),
                "stable_recall": round(m["stable_recall"], 3),
                "accuracy": round(m["accuracy"], 3),
                "critical_recall_with_conservative_rule": round(mc["critical_recall"], 3),
                "share_escalated_by_rule": round(escalated, 3),
            }
        )
    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics.csv", index=False)
    (out / "metrics.md").write_text(res.to_markdown(index=False) if _has_tabulate() else res.to_string(index=False))
    print("\n=== Results (pooled out-of-fold, %d-fold CV) ===" % n_splits)
    print(res.to_string(index=False))

    # Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    labels = [s.value for s in ORDER]
    for ax, name in zip(axes, ("NEWS2", "RF", "GB")):
        cm = confusion_matrix(y, preds[name], labels=[0, 1, 2])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3), labels, rotation=30)
        ax.set_yticks(range(3), labels)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True (KTAS-based)")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=150)

    # Final models on all data (for later use in the simulator)
    for name in ("RF", "GB"):
        model = make_models(args.seed)[name]
        if name == "GB":
            model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        else:
            model.fit(X, y)
        joblib.dump(
            {
                "model": model,
                "order": [s.value for s in ORDER],
                "medians": medians.to_dict(),
                "label_mapping": "KTAS 1-2 CRITICAL, 3 MODERATE, 4-5 STABLE (ASSUMPTION, VERIFY)",
                "feature_fn": "src.ml.classifier.extract_vitals_features (single-reading window)",
            },
            REPO_ROOT / "models" / f"ktas_{name.lower()}.joblib",
        )
    print(f"\nSaved: {out}/metrics.csv, metrics.md, confusion_matrices.png and models/ktas_*.joblib")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
