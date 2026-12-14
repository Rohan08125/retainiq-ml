from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import CATEGORIES, NUMERIC
from src.feature_engineering import (ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, engineer,
                                     engineered_names)


def make_pipeline(estimator, scale=False):
    numerical = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("num", numerical, [*NUMERIC, *ENGINEERED_NUMERIC]),
        ("cat", categorical, [*CATEGORIES, *ENGINEERED_CATEGORICAL]),
    ])
    return Pipeline([
        ("features", FunctionTransformer(engineer, feature_names_out=engineered_names)),
        ("columns", columns),
        ("model", estimator),
    ])
