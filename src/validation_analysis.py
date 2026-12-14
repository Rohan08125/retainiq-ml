"""Compare frozen model settings with paired validation-only AP bootstraps."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import DATA, IBM_SHA256, REPORTS, SEED
from src.data_loader import load_data
from src.predict import read_json
from src.preprocessing import make_pipeline
from src.train import candidates, split

CONTENDERS = ("XGBoost", "Logistic Regression", "Random Forest", "Gradient Boosting")


def compare_validation():
    frame, digest = load_data(DATA)
    if digest != IBM_SHA256:
        raise ValueError("Comparison requires the pinned IBM sample")
    report = read_json(REPORTS / "metrics" / "evaluation.json")
    train, valid, _, y_train, y_valid, _ = split(frame)
    specs = candidates(SEED, weight=2.0)
    results = {row["model"]: row for row in report["validation"]}
    scores = {}
    for name in CONTENDERS:
        pipeline = make_pipeline(specs[name][0], scale=name == "Logistic Regression")
        pipeline.set_params(**results[name]["parameters"]).fit(train, y_train)
        scores[name] = pipeline.predict_proba(valid)[:, 1]

    labels = y_valid.to_numpy()
    aps = {name: average_precision_score(labels, score) for name, score in scores.items()}
    np.testing.assert_allclose(list(aps.values()),
                               [results[name]["average_precision"] for name in CONTENDERS], atol=1e-9, rtol=0)
    rng = np.random.default_rng(SEED)
    positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    samples = np.empty((2000, len(CONTENDERS)))
    for i in range(len(samples)):
        rows = np.concatenate([rng.choice(group, size=len(group), replace=True)
                               for group in (positive, negative)])
        samples[i] = [average_precision_score(labels[rows], scores[name][rows]) for name in CONTENDERS]

    differences = samples[:, :1] - samples[:, 1:]
    lower, upper = np.percentile(differences, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        "comparator": CONTENDERS[1:],
        "xgboost_validation_ap": aps["XGBoost"],
        "comparator_validation_ap": [aps[name] for name in CONTENDERS[1:]],
        "ap_difference": [aps["XGBoost"] - aps[name] for name in CONTENDERS[1:]],
        "bootstrap_p025": lower,
        "bootstrap_p975": upper,
    })


if __name__ == "__main__":
    comparison = compare_validation()
    comparison.to_csv(REPORTS / "metrics" / "validation-ap-bootstrap.csv", index=False)
    print(comparison.to_string(index=False))
