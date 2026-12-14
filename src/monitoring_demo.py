"""Send a simulated inference shift to a locally running IBM sample model."""

import argparse

import httpx

from src.config import API_URL, DATA
from src.data_loader import load_data
from src.predict import validate_batch


def run(base_url):
    comparable = load_data(DATA)[0].sample(160, random_state=42)
    shifted = comparable.assign(Contract="Month-to-month", MonthlyCharges=150., TotalCharges=None)
    with httpx.Client(base_url=base_url, timeout=30) as client:
        for label, frame in [("sample reference traffic", comparable), ("simulated shift", shifted)]:
            payload = {"customers": [row.model_dump() for row in validate_batch(frame)]}
            response = client.post("/predict-batch", json=payload)
            response.raise_for_status()
            status = client.get("/monitoring")
            status.raise_for_status()
            report = status.json()
            flags = [row["feature"] for row in report["features"] if row["flagged"]]
            print(f"{label}: {report['prediction_count']} cumulative scores; flags: {flags}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default=API_URL)
    run(parser.parse_args().api)

