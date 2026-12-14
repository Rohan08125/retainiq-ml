from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import MAX_BATCH

YesNo = Literal["Yes", "No"]
Addon = Literal["Yes", "No", "No internet service"]
Money = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenure: Annotated[int, Field(ge=0)] | None
    MonthlyCharges: Money | None
    TotalCharges: Money | None
    gender: Literal["Female", "Male"] | None
    SeniorCitizen: Literal[0, 1] | None
    Partner: YesNo | None
    Dependents: YesNo | None
    PhoneService: YesNo | None
    MultipleLines: Literal["Yes", "No", "No phone service"] | None
    InternetService: Literal["DSL", "Fiber optic", "No"] | None
    OnlineSecurity: Addon | None
    OnlineBackup: Addon | None
    DeviceProtection: Addon | None
    TechSupport: Addon | None
    StreamingTV: Addon | None
    StreamingMovies: Addon | None
    Contract: Literal["Month-to-month", "One year", "Two year"] | None
    PaperlessBilling: YesNo | None
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)",
                           "Credit card (automatic)"] | None


class BatchRequest(BaseModel):
    customers: Annotated[list[Customer], Field(min_length=1, max_length=MAX_BATCH)]


class Prediction(BaseModel):
    churn_probability: float
    predicted_class: int
    risk_category: Literal["Low", "Medium", "High"]
    model_version: str
    prediction_latency_ms: float


class Contribution(BaseModel):
    feature: str
    contribution: float


class Explanation(Prediction):
    method: str
    baseline_probability: float
    contributions: list[Contribution]
    retention_actions: list[str]
