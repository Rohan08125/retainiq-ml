import argparse
from datetime import datetime, timezone
import json
from importlib.metadata import version as package_version
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import DATA, FEATURES, FIXTURE, IBM_SHA256, MODELS, REPORTS, SEED
from src.data_loader import load_data
from src.evaluate import choose_threshold, curves, metrics
from src.explainability import contributions
from src.monitoring import reference
from src.feature_engineering import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC
from src.preprocessing import make_pipeline


def candidates(seed, weight):
    return {
        "Dummy": (DummyClassifier(), {}),
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=seed),
                                {"C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=seed),
                          {"max_depth": [3, 5, 8, None], "min_samples_leaf": [10, 30, 60],
                           "class_weight": [None, "balanced"]}),
        "Random Forest": (RandomForestClassifier(n_estimators=120, n_jobs=1, random_state=seed),
                          {"max_depth": [5, 9, None], "min_samples_leaf": [3, 12],
                           "class_weight": [None, "balanced"]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=seed),
                              {"n_estimators": [75, 120], "max_depth": [2, 3],
                               "learning_rate": [0.03, 0.08, 0.15]}),
        "XGBoost": (XGBClassifier(n_estimators=120, tree_method="hist", n_jobs=1, random_state=seed),
                    {"max_depth": [2, 3, 5], "learning_rate": [0.03, 0.08, 0.15],
                     "scale_pos_weight": [1.0, weight], "subsample": [0.8, 1.0]}),
    }


def split(frame, seed=SEED):
    x = frame[FEATURES]
    y = frame.Churn.eq("Yes").astype(int)
    development, test, y_dev, y_test = train_test_split(x, y, test_size=.2, stratify=y, random_state=seed)
    train, valid, y_train, y_valid = train_test_split(
        development, y_dev, test_size=.25, stratify=y_dev, random_state=seed)
    return train, valid, test, y_train, y_valid, y_test


def select(train, valid, y_train, y_valid, seed=SEED, iterations=8):
    records, fitted, validation_curves = [], {}, {}
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    # XGBoost uses a fixed weighting candidate rather than estimating prevalence outside each CV fold.
    for name, (estimator, parameters) in candidates(seed, weight=2.0).items():
        start = perf_counter()
        pipeline = make_pipeline(estimator, scale=name == "Logistic Regression")
        if parameters:
            search = RandomizedSearchCV(
                pipeline, {f"model__{key}": values for key, values in parameters.items()},
                n_iter=min(iterations, np.prod([len(v) for v in parameters.values()])),
                scoring="average_precision", cv=cv, random_state=seed, n_jobs=1, error_score="raise")
            search.fit(train, y_train)
            pipeline, best, cv_ap = search.best_estimator_, search.best_params_, search.best_score_
        else:
            cv_ap = cross_val_score(pipeline, train, y_train, scoring="average_precision", cv=cv).mean()
            pipeline.fit(train, y_train)
            best = {}
        elapsed = perf_counter() - start
        scores = pipeline.predict_proba(valid)[:, 1]
        fitted[name] = pipeline
        records.append({"model": name, "cv_average_precision": float(cv_ap), "parameters": best,
                        "training_seconds": elapsed, **metrics(y_valid, scores, .5)})
        validation_curves[name] = curves(y_valid, scores)
        print(f"{name}: CV AP {cv_ap:.4f}, validation AP {records[-1]['average_precision']:.4f}", flush=True)
    winner = max(records, key=lambda row: row["average_precision"])["model"]
    model = fitted[winner]
    threshold, tradeoffs = choose_threshold(y_valid, model.predict_proba(valid)[:, 1])
    return model, winner, threshold, records, validation_curves, tradeoffs


def track(report, metadata, artifact, model_root):
    import mlflow

    mlflow.set_tracking_uri((model_root.parent / "mlruns").resolve().as_uri())
    mlflow.set_experiment("RetainIQ model comparison")
    for row in report["validation"]:
        with mlflow.start_run(run_name=row["model"]):
            mlflow.log_params({"seed": metadata["seed"], "dataset_sha256": metadata["dataset_sha256"],
                               **row["parameters"]})
            mlflow.log_dict(metadata["feature_configuration"], "features.json")
            mlflow.log_metrics({key: value for key, value in row.items()
                                if isinstance(value, (int, float))})
            if row["model"] == metadata["model"]:
                mlflow.log_metrics({f"test_{k}": v for k, v in report["test"].items()
                                    if isinstance(v, (int, float))})
                mlflow.log_param("threshold", metadata["threshold"])
                mlflow.log_param("model_version", metadata["version"])
                mlflow.log_artifact(str(artifact))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def train_model(path=DATA, model_root=MODELS, report_root=REPORTS, *,
                iterations=8, seed=SEED, tracking=True, synthetic=False):
    frame, digest = load_data(path)
    if not synthetic and digest != IBM_SHA256:
        raise ValueError("IBM training requires the pinned IBM sample checksum")
    train, valid, test, y_train, y_valid, y_test = split(frame, seed)
    model, winner, threshold, rows, comparisons, tradeoffs = select(
        train, valid, y_train, y_valid, seed, iterations)
    test_scores = model.predict_proba(test)[:, 1]
    report = {"validation": rows, "validation_curves": comparisons,
              "test": metrics(y_test, test_scores, threshold),
              "test_curves": curves(y_test, test_scores), "threshold_tradeoffs": tradeoffs}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version = f"{stamp}-{digest[:8]}-{uuid4().hex[:6]}"
    background = train.sample(min(32, len(train)), random_state=seed).reset_index(drop=True)
    validation_scores = model.predict_proba(valid)[:, 1]
    random_examples = valid.sample(min(80, len(valid)), random_state=seed)
    high_examples = valid.iloc[np.argsort(validation_scores)[-3:][::-1]]
    examples = pd.concat([random_examples, high_examples]).reset_index(drop=True)
    values, bases, method = contributions(model, background, examples)
    importance = pd.Series(np.abs(values[:len(random_examples)]).mean(axis=0), index=FEATURES)
    report["explainability"] = {
        "method": method, "global": importance.sort_values(ascending=False).to_dict(),
        "summary": [{"feature": field, "value": str(examples[field].iloc[i]),
                     "contribution": float(values[i, j])}
                    for i in range(len(random_examples)) for j, field in enumerate(FEATURES)],
        "highest_scoring_validation_examples": [
            {"probability": float(score), "baseline": float(base),
             "contributions": dict(zip(FEATURES, value.tolist()))}
            for score, value, base in zip(model.predict_proba(high_examples)[:, 1], values[-3:], bases[-3:])
        ],
    }
    metadata = {"version": version, "model": winner, "threshold": threshold,
                "dataset_sha256": digest, "dataset": "Synthetic QA fixture" if synthetic else "IBM Telco sample",
                "features": FEATURES, "seed": seed, "rows": len(frame), "columns": len(frame.columns),
                "feature_configuration": {"raw": FEATURES, "engineered_numeric": ENGINEERED_NUMERIC,
                                          "engineered_categorical": ENGINEERED_CATEGORICAL},
                "package_versions": {name: package_version(name) for name in
                                     ["scikit-learn", "xgboost", "pandas", "numpy", "joblib", "shap"]},
                "split_sizes": {"train": len(train), "validation": len(valid), "test": len(test)}}
    version_root = model_root / version
    version_root.mkdir(parents=True)
    artifact = version_root / "pipeline.joblib"
    joblib.dump({"model": model, "background": background,
                 "reference": reference(train, model.predict_proba(train)[:, 1])}, artifact, compress=3)
    write_json(version_root / "metadata.json", metadata)
    write_json(version_root / "evaluation.json", report)
    if tracking:
        track(report, metadata, artifact, model_root)
    metrics_dir = report_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    write_json(metrics_dir / "evaluation.json", report)
    write_json(metrics_dir / "model_metadata.json", metadata)
    pd.DataFrame(rows).to_csv(metrics_dir / "validation.csv", index=False)
    pd.DataFrame([{"model": winner, "threshold": threshold, **report["test"]}]).to_csv(
        metrics_dir / "test.csv", index=False)
    if report_root == REPORTS:
        from src.plots import training_plots
        training_plots(report, report_root / "figures")
    pointer = model_root / f".{version}.txt"
    pointer.write_text(version, encoding="ascii")
    pointer.replace(model_root / "current.txt")
    return metadata, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--iterations", default=8, type=int)
    parser.add_argument("--no-tracking", action="store_true")
    options = parser.parse_args()
    if options.iterations < 1:
        parser.error("--iterations must be positive")
    # Keep fixture builds isolated from IBM results and serving artifacts.
    train_model(FIXTURE if options.synthetic else DATA,
                MODELS / "fixture" if options.synthetic else MODELS,
                REPORTS / "fixture" if options.synthetic else REPORTS,
                iterations=options.iterations, tracking=not options.no_tracking, synthetic=options.synthetic)



