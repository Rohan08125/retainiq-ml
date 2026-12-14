import json
import re
from threading import Lock
from time import perf_counter

import joblib
import pandas as pd
from pydantic import ValidationError

from api.schemas import Customer
from src.business_analytics import actions
from src.config import FEATURES, MAX_BATCH, MODELS
from src.explainability import contributions
from src.monitoring import Monitor


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_batch(frame):
    if not 1 <= len(frame) <= MAX_BATCH:
        raise ValueError(f"Upload between 1 and {MAX_BATCH} rows")
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    raw = frame[FEATURES].astype(object).where(frame[FEATURES].notna(), None)
    customers = []
    for pos, values in enumerate(raw.to_dict("records"), start=2):
        try:
            customers.append(Customer.model_validate(values))
        except ValidationError as error:
            issues = ", ".join(f"{e['loc'][0]}: {e['msg']}" for e in error.errors())
            raise ValueError(f"CSV row {pos}: {issues}") from error
    return customers


class Predictor:
    def __init__(self, root=MODELS):
        directory = root.resolve()
        version = (directory / "current.txt").read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{8}-[a-f0-9]{6}", version):
            raise ValueError("Invalid model version pointer")
        version_dir = directory / version
        if version_dir.resolve() != version_dir:
            raise ValueError("Model version must be inside the trusted model directory")
        for filename in ["metadata.json", "evaluation.json", "pipeline.joblib"]:
            file = version_dir / filename
            if file.resolve() != file or not file.is_file():
                raise ValueError(f"Missing or nonlocal artifact: {filename}")
        self.metadata = read_json(version_dir / "metadata.json")
        if self.metadata["version"] != version or self.metadata["features"] != FEATURES:
            raise ValueError("Model metadata does not match the serving contract")
        self.report = read_json(version_dir / "evaluation.json")
        payload = joblib.load(version_dir / "pipeline.joblib")
        self.model = payload["model"]
        self.background = payload["background"]
        self.monitor = Monitor(payload["reference"])
        self.explanation_lock = Lock()

    def score_frame(self, frame, *, record=True):
        start = perf_counter()
        scores = self.model.predict_proba(frame)[:, 1]
        latency = (perf_counter() - start) * 1000 / len(frame)
        threshold = self.metadata["threshold"]
        if record:
            self.monitor.record(frame, scores, latency)
        return [
            {"churn_probability": float(score), "predicted_class": int(score >= threshold),
             "risk_category": "High" if score >= threshold else "Medium" if score >= threshold / 2 else "Low",
             "model_version": self.metadata["version"], "prediction_latency_ms": latency}
            for score in scores
        ]

    def predict(self, customers):
        return self.score_frame(pd.DataFrame([customer.model_dump() for customer in customers], columns=FEATURES))

    def explain(self, customer):
        frame = pd.DataFrame([customer.model_dump()], columns=FEATURES)
        result = self.score_frame(frame)[0]
        with self.explanation_lock:
            values, bases, method = contributions(self.model, self.background, frame)
        factors = sorted(zip(FEATURES, values[0]), key=lambda item: abs(item[1]), reverse=True)
        return {**result, "method": method, "baseline_probability": float(bases[0]),
                "contributions": [{"feature": feature, "contribution": float(value)} for feature, value in factors],
                "retention_actions": actions(customer.model_dump(), result["risk_category"])}
