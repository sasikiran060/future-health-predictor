import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from health_data import atomic_write, utc_now

UCI_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
NHANES_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt"
SEED = 42
VERSION = "cleveland-2"
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope"]
COLUMNS = (
    "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal num"
).split()


def source_bytes(path, url):
    if path:
        return Path(path).read_bytes()
    with urlopen(url, timeout=45) as response:
        payload = response.read(12_000_001)
    if len(payload) > 12_000_000:
        raise ValueError("Public research download exceeded size limit")
    return payload


def cleveland(payload):
    with ZipFile(io.BytesIO(payload)) as archive:
        member = archive.getinfo("processed.cleveland.data")
        if member.file_size > 100_000:
            raise ValueError("Unexpected Cleveland file size")
        with archive.open(member) as data:
            frame = pd.read_csv(data, header=None, na_values="?")
    if frame.shape != (303, len(COLUMNS)):
        raise ValueError("Unexpected Cleveland cohort shape")
    frame.columns = COLUMNS
    frame = frame[CATEGORICAL + NUMERIC + ["num"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all() or not frame["num"].isin(range(5)).all():
        raise ValueError("Invalid Cleveland predictor or outcome")
    return unique_records(frame)


def unique_records(frame):
    predictors = CATEGORICAL + NUMERIC
    frame = frame.assign(outcome=frame["num"].gt(0).astype(int))
    if frame.groupby(predictors)["outcome"].nunique().gt(1).any():
        raise ValueError("Conflicting labels for identical predictor records")
    frame = frame.drop_duplicates(subset=predictors)
    return frame[predictors], frame["outcome"]


def metrics(y, probabilities):
    predicted = probabilities >= 0.5
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "pr_auc_average_precision": average_precision_score(y, probabilities),
        "brier": brier_score_loss(y, probabilities),
    }


def discrimination_intervals(y, probabilities, repeats=2000):
    rng = np.random.default_rng(SEED)
    outcome = np.asarray(y)
    negatives = np.flatnonzero(outcome == 0)
    positives = np.flatnonzero(outcome == 1)
    estimates = []
    for _ in range(repeats):
        sample = np.concatenate([
            rng.choice(negatives, len(negatives), replace=True),
            rng.choice(positives, len(positives), replace=True),
        ])
        estimates.append([
            roc_auc_score(outcome[sample], probabilities[sample]),
            average_precision_score(outcome[sample], probabilities[sample]),
        ])
    lower, upper = np.percentile(estimates, [2.5, 97.5], axis=0)
    return {
        metric: {"lower": float(low), "upper": float(high)}
        for metric, low, high in zip(("ROC-AUC", "Average precision"), lower, upper)
    }


def evaluate(payload):
    x, y = cleveland(payload)
    dev_x, test_x, dev_y, test_y = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y,
    )
    train_x, val_x, train_y, val_y = train_test_split(
        dev_x, dev_y, test_size=0.25, random_state=SEED, stratify=dev_y,
    )
    estimators = {
        "Prevalence baseline": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=SEED, min_samples_leaf=5),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    fitted = {}
    validation = {}
    for name, estimator in estimators.items():
        preprocess = ColumnTransformer([
            ("scaled", StandardScaler(), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ])
        model = make_pipeline(preprocess, estimator).fit(train_x, train_y)
        fitted[name] = model
        validation[name] = metrics(val_y, model.predict_proba(val_x)[:, 1])
    selected = max(tuple(estimators)[1:], key=lambda name: validation[name]["pr_auc_average_precision"])
    chosen = fitted[selected]
    test_scores = {name: metrics(test_y, model.predict_proba(test_x)[:, 1])
                   for name, model in fitted.items()}
    probabilities = chosen.predict_proba(test_x)[:, 1]
    observed, predicted = calibration_curve(test_y, probabilities, n_bins=5, strategy="quantile")
    importance = permutation_importance(
        chosen, test_x, test_y, scoring="average_precision", n_repeats=20, random_state=SEED,
    )
    subgroups = {}
    for code, label in ((0, "Recorded female"), (1, "Recorded male")):
        mask = test_x["sex"].eq(code)
        outcome = test_y[mask]
        subgroups[label] = (
            metrics(outcome, probabilities[mask]) if len(outcome) >= 20 and outcome.nunique() == 2
            else {"n": len(outcome), "suppressed": True}
        )
    digest = hashlib.sha256(payload).hexdigest()
    return chosen, {
        "version": f"{VERSION}-{digest[:12]}-sklearn{sklearn.__version__}",
        "source": UCI_URL, "sha256": digest, "evaluated_utc": utc_now(),
        "scikit_learn": sklearn.__version__, "seed": SEED, "threshold": 0.5,
        "split_sizes": {"train": len(train_y), "validation": len(val_y), "test": len(test_y)},
        "selected": selected, "validation": validation, "test": test_scores,
        "source_rows": 303, "unique_predictor_rows": len(x),
        "test_discrimination_ci_95": discrimination_intervals(test_y, probabilities),
        "calibration": {"Mean predicted": predicted.tolist(), "Observed fraction": observed.tolist()},
        "importance": dict(zip(test_x.columns, importance.importances_mean.tolist())),
        "subgroups": subgroups,
    }


def nhanes_summary(payload):
    frame = pd.read_sas(io.BytesIO(payload), format="xport")
    required = {"SEQN", "RIDAGEYR", "RIAGENDR", "WTINT2YR", "SDMVSTRA", "SDMVPSU"}
    if not required.issubset(frame) or not frame["SEQN"].is_unique or frame.empty:
        raise ValueError("Invalid NHANES demographics file")
    if not frame["RIDAGEYR"].between(0, 80).all() or not frame["RIAGENDR"].isin([1, 2]).all():
        raise ValueError("Unexpected NHANES demographic codes")
    counts = pd.cut(frame["RIDAGEYR"], [-1, 17, 39, 59, 80],
                    labels=["0–17", "18–39", "40–59", "60+"]).value_counts(sort=False)
    return {
        "source": NHANES_URL, "cycle": "2017–2018", "rows": len(frame),
        "sha256": hashlib.sha256(payload).hexdigest(), "retrieved_utc": utc_now(),
        "unweighted_sample_age_counts": {str(age): int(count) for age, count in counts.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uci-file")
    parser.add_argument("--nhanes-file")
    parser.add_argument("--directory", default="research_output")
    args = parser.parse_args()
    output = Path(args.directory)
    output.mkdir(parents=True, exist_ok=True)
    model, evaluation = evaluate(source_bytes(args.uci_file, UCI_URL))
    summary = nhanes_summary(source_bytes(args.nhanes_file, NHANES_URL))
    evaluation["input_mode"] = "local file" if args.uci_file else "official download"
    summary["input_mode"] = "local file" if args.nhanes_file else "official download"
    model_path = output / f'{evaluation["version"]}.joblib'
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    atomic_write(model_path, buffer.getvalue())
    evaluation["model_sha256"] = hashlib.sha256(buffer.getvalue()).hexdigest()
    atomic_write(output / "evaluation.json", json.dumps(evaluation, indent=2).encode())
    atomic_write(output / "nhanes.json", json.dumps(summary, indent=2).encode())
    print(json.dumps({"version": evaluation["version"], "splits": evaluation["split_sizes"],
                      "nhanes_rows": summary["rows"]}))


if __name__ == "__main__":
    main()
