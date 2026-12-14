import argparse
import hashlib
import io
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src.config import CATEGORIES, DATA, FEATURES, FIXTURE, IBM_SHA256, NUMERIC, SEED, SOURCE


def parse_csv(source):
    raw = pd.read_csv(source)
    required = {"customerID", "Churn", *FEATURES}
    if set(raw.columns) != required:
        raise ValueError(f"Missing columns {required - set(raw)}; extra columns {set(raw) - required}")
    return raw


def validate(raw):
    frame = raw.drop_duplicates().copy()
    if frame.customerID.isna().any() or frame.customerID.duplicated().any():
        raise ValueError("Customer IDs must be unique and present after exact deduplication")
    if not frame.Churn.isin(["Yes", "No"]).all():
        raise ValueError("Churn must be Yes or No")
    for field in NUMERIC:
        values = frame[field].replace(r"^\s*$", np.nan, regex=True)
        frame[field] = pd.to_numeric(values, errors="raise")
        if not np.isfinite(frame[field].dropna()).all() or frame[field].lt(0).any():
            raise ValueError(f"{field} must be finite and nonnegative")
    if frame.tenure.dropna().mod(1).ne(0).any():
        raise ValueError("tenure must be a whole number of months")
    for field, allowed in CATEGORIES.items():
        if not frame[field].dropna().isin(allowed).all():
            raise ValueError(f"Unexpected values for {field}")
    return frame


def load_data(path=DATA):
    payload = path.read_bytes()
    frame = validate(parse_csv(io.BytesIO(payload)))
    return frame, hashlib.sha256(payload).hexdigest()


def download():
    with urlopen(SOURCE, timeout=30) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != IBM_SHA256:
        raise ValueError(f"Unexpected upstream IBM dataset checksum: {digest}")
    raw = parse_csv(io.BytesIO(payload))
    if raw.shape != (7043, 21):
        raise ValueError(f"Unexpected IBM dataset dimensions: {raw.shape}")
    validate(raw)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    temporary = DATA.with_suffix(".tmp")
    temporary.write_bytes(payload)
    temporary.replace(DATA)
    print(f"IBM sample {raw.shape}; SHA-256 {digest}")


def make_fixture(rows=400, seed=SEED):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({field: rng.choice(options, rows) for field, options in CATEGORIES.items()})
    frame["customerID"] = [f"fixture-{i:04d}" for i in range(rows)]
    frame["tenure"] = rng.integers(0, 73, rows)
    frame["MonthlyCharges"] = rng.uniform(20, 115, rows).round(2)
    frame["TotalCharges"] = (frame.tenure * frame.MonthlyCharges).round(2)
    frame.loc[frame.tenure.eq(0), "TotalCharges"] = np.nan
    from src.config import ADDONS
    frame.loc[frame.InternetService.eq("No"), ADDONS] = "No internet service"
    frame.loc[frame.PhoneService.eq("No"), "MultipleLines"] = "No phone service"
    frame.loc[frame.PhoneService.eq("Yes") & frame.MultipleLines.eq("No phone service"), "MultipleLines"] = "No"
    frame[ADDONS] = frame[ADDONS].mask(
        frame.InternetService.ne("No").to_numpy()[:, None] & frame[ADDONS].eq("No internet service"), "No")
    logit = -1.8 + 1.2 * frame.Contract.eq("Month-to-month") - 0.02 * frame.tenure
    logit += 0.8 * frame.InternetService.eq("Fiber optic") + 0.015 * (frame.MonthlyCharges - 60)
    frame["Churn"] = np.where(rng.random(rows) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["download", "fixture"])
    if parser.parse_args().action == "download":
        download()
    else:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        make_fixture().to_csv(FIXTURE, index=False)
        print(f"Synthetic QA data written to {FIXTURE}")

