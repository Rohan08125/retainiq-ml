from collections import deque
from threading import Lock

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from src.config import CATEGORIES, DRIFT_LIMIT, NUMERIC


def as_labels(series):
    if series.name == "SeniorCitizen" and pd.api.types.is_numeric_dtype(series):
        series = series.astype("Int64")
    return series.astype("string").fillna("<missing>")


def distribution(series, cuts=None):
    if cuts is not None:
        labels = pd.Series(np.searchsorted(cuts, series.to_numpy(dtype=float, na_value=0.), side="right"), index=series.index)
        series = labels.where(series.notna()).astype("Int64")
    return as_labels(series).value_counts().to_dict()


def reference(frame, scores):
    score_series = pd.Series(scores, index=frame.index)
    augmented = frame.assign(score=score_series)
    profiles = {}
    for name in [*NUMERIC, *CATEGORIES, "score"]:
        series = augmented[name]
        cuts = None
        if name in [*NUMERIC, "score"]:
            cuts = np.unique(series.dropna().quantile(np.arange(0.1, 1, 0.1))).tolist()
            cuts = [float(cut) for cut in cuts if np.isfinite(cut)]
        profiles[name] = {"cuts": cuts, "counts": distribution(series, cuts),
                          "missing_rate": float(series.isna().mean())}
    return profiles


def compare(profiles, frame, limit=DRIFT_LIMIT):
    results = []
    for name, ref in profiles.items():
        current = distribution(frame[name], ref["cuts"])
        keys = sorted(set(ref["counts"]) | set(current))
        divergence = float(jensenshannon([ref["counts"].get(k, 0) for k in keys],
                                        [current.get(k, 0) for k in keys], base=2) ** 2)
        missing = float(frame[name].isna().mean())
        delta = missing - ref["missing_rate"]
        results.append({"feature": name, "js_divergence": divergence, "missing_rate": missing,
                        "missing_rate_delta": delta, "flagged": max(divergence, abs(delta)) >= limit})
    return results


class Monitor:
    def __init__(self, profiles, window=1000, minimum=30):
        self.profiles = profiles
        self.events = deque(maxlen=window)
        self.minimum = minimum
        self.lock = Lock()
        self.count = 0

    def record(self, frame, scores, latency):
        # Persist only reference bin indices and allowlisted categorical values in memory.
        binned = {}
        for name, profile in self.profiles.items():
            series = pd.Series(scores, index=frame.index) if name == "score" else frame[name]
            if profile["cuts"] is not None:
                labels = np.searchsorted(profile["cuts"], series.to_numpy(dtype=float, na_value=0.), side="right")
                series = pd.Series(labels, index=series.index).where(series.notna())
                series = series.astype("Int64").astype("string")
            binned[name] = as_labels(series)
        records = pd.DataFrame(binned).to_dict("records")
        with self.lock:
            self.events.extend((record, latency) for record in records)
            self.count += len(records)

    def summary(self):
        with self.lock:
            events, count = list(self.events), self.count
        output = {"scope": "Local process since startup", "prediction_count": count,
                  "window_count": len(events), "minimum_window": self.minimum,
                  "drift_threshold": DRIFT_LIMIT, "p95_scoring_ms_per_customer": None,
                  "score_distribution": {}, "features": []}
        if not events:
            return output
        rows, latencies = zip(*events)
        frame = pd.DataFrame(rows, dtype="string")
        frame = frame.mask(frame.eq("<missing>"))
        output["p95_scoring_ms_per_customer"] = float(np.percentile(latencies, 95))
        output["score_distribution"] = distribution(frame["score"])
        output["score_bin_boundaries"] = self.profiles["score"]["cuts"]
        if len(events) >= self.minimum:
            binned_profiles = {name: {**values, "cuts": None} for name, values in self.profiles.items()}
            output["features"] = compare(binned_profiles, frame)
        return output


