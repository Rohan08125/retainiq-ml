import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.main import create_app
from api.schemas import Customer
from src.config import FEATURES
from src.data_loader import load_data, make_fixture, parse_csv, validate
from src.feature_engineering import engineer
from src.monitoring import Monitor, compare, reference
from src.predict import Predictor, validate_batch
from src.train import split, train_model


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    path = tmp_path_factory.mktemp("run")
    data = path / "synthetic.csv"
    make_fixture(260).to_csv(data, index=False)
    root = path / "models"
    metadata, report = train_model(data, root, path / "reports", iterations=1, tracking=False, synthetic=True)
    frame, digest = load_data(data)
    return root, frame, digest, metadata, report


def test_data_validation_and_duplicate_handling(tmp_path):
    sample = make_fixture(200)
    sample.TotalCharges = sample.TotalCharges.astype(object)
    sample.loc[0, "TotalCharges"] = " "
    path = tmp_path / "data.csv"
    pd.concat([sample, sample.iloc[:1]]).to_csv(path, index=False)
    frame, digest = load_data(path)
    assert len(frame) == 200 and len(digest) == 64
    assert np.isnan(frame.TotalCharges.iloc[0])
    sample.to_csv(path, index=False)
    raw = parse_csv(path)
    raw.loc[0, "customerID"] = raw.customerID.iloc[1]
    with pytest.raises(ValueError, match="unique"):
        validate(raw)


def test_feature_derivations():
    source = make_fixture(100).iloc[:2].copy()
    source["tenure"] = [0, 14]
    source["TotalCharges"] = [np.nan, 700]
    source["TechSupport"] = [None, "No"]
    result = engineer(source)
    assert np.isnan(result.average_monthly_spending.iloc[0])
    assert np.isnan(result.subscribed_services.iloc[0])
    assert result.average_monthly_spending.iloc[1] == 50
    assert result.tenure_group.tolist() == ["0–12", "13–24"]
    assert "customerID" not in result and "Churn" not in result


def test_schema_and_batch(bundle):
    frame = bundle[1]
    valid = validate_batch(frame.iloc[:2])
    assert len(valid) == 2
    assert Customer.model_validate(valid[0].model_dump()).tenure >= 0
    with pytest.raises(ValidationError):
        Customer.model_validate({**valid[0].model_dump(), "MonthlyCharges": -2})
    with pytest.raises(ValueError, match="CSV row 2"):
        validate_batch(frame.iloc[:2].assign(Contract="invalid"))
    with pytest.raises(ValueError, match="Missing columns"):
        validate_batch(frame.iloc[:2].drop(columns="tenure"))


def test_training_evidence_and_holdout_isolation(bundle, monkeypatch, tmp_path):
    from src import train as training

    root, frame, digest, metadata, report = bundle
    train, valid, test, _, y_valid, _ = split(frame)
    assert set(train.index).isdisjoint(valid.index.union(test.index))
    assert set(valid.index).isdisjoint(test.index)
    assert metadata["dataset_sha256"] == digest
    assert len(report["validation"]) == 6
    assert metadata["model"] == max(report["validation"], key=lambda row: row["average_precision"])["model"]
    model = Predictor(root).model
    stats = model.named_steps["columns"].named_transformers_["num"].named_steps["impute"].statistics_
    assert stats[0] == train.tenure.median()
    from src.evaluate import choose_threshold
    assert metadata["threshold"] == choose_threshold(y_valid, model.predict_proba(valid)[:, 1])[0]

    # The selection function receives the development partitions only.
    import inspect
    assert "test" not in inspect.signature(training.select).parameters
    # Reversing held-out labels cannot change the selected model or threshold.
    original_split = training.split
    def flip_holdout(*args, **kwargs):
        *partitions, held_out = original_split(*args, **kwargs)
        return *partitions, 1 - held_out
    monkeypatch.setattr(training, "split", flip_holdout)
    path = tmp_path / "fixture.csv"
    make_fixture(260).to_csv(path, index=False)
    altered, altered_report = train_model(path, tmp_path / "models", tmp_path / "reports",
                                          iterations=1, tracking=False, synthetic=True)
    assert altered["model"] == metadata["model"]
    assert altered["threshold"] == metadata["threshold"]
    assert altered_report["test"]["roc_auc"] == pytest.approx(1 - report["test"]["roc_auc"])


def test_artifact_pointer_validation(tmp_path):
    (tmp_path / "current.txt").write_text("../other")
    with pytest.raises(ValueError, match="Invalid model version"):
        Predictor(tmp_path)


def test_api_endpoints_and_prediction_consistency(bundle):
    root, frame, _, metadata, _ = bundle
    predictor = Predictor(root)
    rows = validate_batch(frame.iloc[:35])
    payload = [row.model_dump() for row in rows]
    direct = predictor.model.predict_proba(pd.DataFrame(payload, columns=FEATURES))[:, 1]
    with TestClient(create_app(lambda: predictor)) as client:
        assert client.get("/health").json()["model_ready"]
        assert client.get("/model-info").json() == metadata
        assert "test" in client.get("/metrics").json()
        single = client.post("/predict", json=payload[0])
        assert single.status_code == 200
        assert single.json()["churn_probability"] == pytest.approx(direct[0])
        batch = client.post("/predict-batch", json={"customers": payload})
        assert batch.status_code == 200
        assert [row["churn_probability"] for row in batch.json()] == pytest.approx(direct)
        invalid = {**payload[0], "tenure": -100}
        assert client.post("/predict", json=invalid).status_code == 422
        assert client.post("/predict-batch", json={"customers": []}).status_code == 422
        assert client.post("/predict-batch", json={"customers": payload[:1] * 1001}).status_code == 422
        missing = client.post("/predict", json=dict.fromkeys(FEATURES))
        assert missing.status_code == 200
        explain = client.post("/explain", json=payload[0])
        assert explain.status_code == 200
        result = explain.json()
        assert len(result["contributions"]) == len(FEATURES)
        assert result["retention_actions"]
        if result["method"] == "Permutation SHAP":
            assert result["baseline_probability"] + sum(c["contribution"] for c in result["contributions"]) == pytest.approx(direct[0])
        monitor = client.get("/monitoring").json()
        assert monitor["prediction_count"] == 38
        assert len(monitor["features"]) == len(FEATURES) + 1
        assert client.get("/docs").status_code == 200


def test_drift_and_missing_rate():
    base = make_fixture(200)[FEATURES]
    scores = np.linspace(.1, .8, len(base))
    profiles = reference(base, scores)
    identical = compare(profiles, base.assign(score=scores))
    assert all(feature["js_divergence"] == pytest.approx(0) for feature in identical)
    shifted = base.assign(MonthlyCharges=500., TotalCharges=np.nan, Contract="Two year")
    monitor = Monitor(profiles)
    monitor.record(shifted, scores, 2.5)
    result = {row["feature"]: row for row in monitor.summary()["features"]}
    assert result["MonthlyCharges"]["flagged"]
    assert result["Contract"]["flagged"]
    assert result["TotalCharges"]["missing_rate"] == 1.
    assert result["score"]["js_divergence"] == pytest.approx(0)


def test_api_before_training(tmp_path):
    with TestClient(create_app(lambda: Predictor(tmp_path))) as client:
        assert not client.get("/health").json()["model_ready"]
        assert client.get("/model-info").status_code == 503



def test_cross_validation_imputer_uses_each_fold_training_rows():
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from src.preprocessing import make_pipeline

    frame = make_fixture(120)
    features = frame[FEATURES].assign(tenure=np.arange(len(frame)))
    labels = frame.Churn.eq("Yes")
    folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=42).split(features, labels))
    result = cross_validate(make_pipeline(DummyClassifier()), features, labels, cv=folds,
                            return_estimator=True, error_score="raise")
    for (indices, _), fitted in zip(folds, result["estimator"], strict=True):
        imputer = fitted["columns"].named_transformers_["num"]["impute"]
        assert imputer.statistics_[0] == features.iloc[indices].tenure.median()


def test_xgboost_single_and_batch_predictions_survive_reload(tmp_path):
    import joblib
    from xgboost import XGBClassifier
    from src.preprocessing import make_pipeline

    sample = make_fixture(120)
    pipeline = make_pipeline(XGBClassifier(n_estimators=8, max_depth=2,
                                            tree_method="hist", n_jobs=1, random_state=42))
    pipeline.fit(sample[FEATURES], sample.Churn.eq("Yes").astype(int))
    payload = [row.model_dump() for row in validate_batch(sample.iloc[:12])]
    rows = pd.DataFrame(payload, columns=FEATURES)
    expected = pipeline.predict_proba(rows)[:, 1]
    path = tmp_path / "pipeline.joblib"
    joblib.dump(pipeline, path)
    loaded = joblib.load(path)
    np.testing.assert_array_equal(loaded.predict_proba(rows)[:, 1], expected)
    for position in range(len(rows)):
        assert loaded.predict_proba(rows.iloc[[position]])[0, 1] == expected[position]


def test_verify_ibm_checksum_and_reject_substitute(tmp_path):
    from src.config import DATA, IBM_SHA256

    frame, digest = load_data(DATA)
    assert digest == IBM_SHA256
    assert frame.shape == (7043, 21)
    alternate = tmp_path / "substitute.csv"
    alternate.write_bytes(DATA.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        train_model(alternate, tmp_path / "models", tmp_path / "reports", tracking=False)


def test_api_explanation_requires_shap_additivity(bundle):
    from src.explainability import shap_values

    predictor = Predictor(bundle[0])
    rows = validate_batch(bundle[1].iloc[:2])
    payload = [customer.model_dump() for customer in rows]
    features = pd.DataFrame(payload, columns=FEATURES)
    values, baselines, method = shap_values(predictor.model, predictor.background, features)
    assert method == "Permutation SHAP"
    assert values.shape == (2, len(FEATURES))
    np.testing.assert_allclose(baselines + values.sum(axis=1),
                               predictor.model.predict_proba(features)[:, 1], atol=1e-7)



def test_threshold_uses_cost_and_prefers_higher_cutoff_on_ties():
    from src.evaluate import choose_threshold

    threshold, tradeoffs = choose_threshold(np.array([1, 0]), np.array([.30, .10]))
    chosen = next(row for row in tradeoffs if row["threshold"] == threshold)
    at_default = next(row for row in tradeoffs if row["threshold"] == .50)
    assert threshold == pytest.approx(.30)
    assert chosen["cost_per_customer"] == 10
    assert chosen["recall"] == 1
    assert at_default["cost_per_customer"] == 50
    assert at_default["recall"] == 0
