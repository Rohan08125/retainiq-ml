import numpy as np
import pandas as pd

from src.config import ADDONS, FEATURES, NUMERIC

ENGINEERED_NUMERIC = ["average_monthly_spending", "subscribed_services", "monthly_contract"]
ENGINEERED_CATEGORICAL = ["tenure_group"]


def engineer(frame):
    result = frame.loc[:, FEATURES].copy()
    result = result.where(result.notna(), np.nan)
    for field in NUMERIC + ["SeniorCitizen"]:
        result[field] = pd.to_numeric(result[field])
    result["SeniorCitizen"] = result.SeniorCitizen.map({0: "No", 1: "Yes"})
    result["average_monthly_spending"] = result.TotalCharges.div(result.tenure.where(result.tenure.gt(0)))
    services = result[[*ADDONS, "PhoneService", "InternetService", "MultipleLines"]]
    subscribed = services.eq("Yes").sum(axis=1) + services.InternetService.isin(["DSL", "Fiber optic"])
    result["subscribed_services"] = subscribed.where(services.notna().all(axis=1)).astype(float)
    result["monthly_contract"] = result.Contract.map({"Month-to-month": 1, "One year": 0, "Two year": 0})
    result["tenure_group"] = pd.cut(result.tenure, [-1, 12, 24, 48, np.inf],
                                   labels=["0–12", "13–24", "25–48", "49+"]).astype(object)
    return result


def engineered_names(transformer, names):
    return np.asarray([*names, *ENGINEERED_NUMERIC, *ENGINEERED_CATEGORICAL], dtype=object)


