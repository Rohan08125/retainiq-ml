import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "telco.csv"
FIXTURE = ROOT / "data" / "fixtures" / "synthetic.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
DEFAULT_API_PORT = 18002
DEFAULT_DASHBOARD_PORT = 18503
HOST = "127.0.0.1"
API_URL = os.getenv("RETAINIQ_API_URL", f"http://{HOST}:{os.getenv('RETAINIQ_API_PORT', DEFAULT_API_PORT)}")
SEED = 42
MAX_BATCH = 1000
CONTACT_COST = 20
MISSED_CHURN_COST = 100
DRIFT_LIMIT = float(os.getenv("RETAINIQ_DRIFT_LIMIT", "0.10"))
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]
YES_NO = ("Yes", "No")
CATEGORIES = {
    "gender": ("Female", "Male"),
    "SeniorCitizen": (0, 1),
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": (*YES_NO, "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    **{field: (*YES_NO, "No internet service") for field in ADDONS},
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": YES_NO,
    "PaymentMethod": ("Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"),
}
FEATURES = [*NUMERIC, *CATEGORIES]
SOURCE = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
          "master/data/Telco-Customer-Churn.csv")

IBM_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

