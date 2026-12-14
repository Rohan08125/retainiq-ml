# RetainIQ ML code map

| Stage | File and entry point | What to inspect |
| --- | --- | --- |
| Dataset | [src/data_loader.py](../src/data_loader.py), `download`, `load_data` | Columns, domains, blanks, duplicate handling and SHA-256 |
| Exploration | [src/eda.py](../src/eda.py), `run` | Prevalence, data quality, cohort comparisons |
| Raw inputs | [src/config.py](../src/config.py), `FEATURES` | Allowlisted input columns and shared constants |
| Row transforms | [src/feature_engineering.py](../src/feature_engineering.py), `engineer` | Spending, service count, monthly-contract flag and tenure buckets |
| Fitted transforms | [src/preprocessing.py](../src/preprocessing.py), `make_pipeline` | Medians, encoding, optional scaling and classifier |
| Training | [src/train.py](../src/train.py), `split`, `select`, `train_model` | Stratification, searches, model selection, holdout, version and MLflow |
| Evaluation | [src/evaluate.py](../src/evaluate.py), `metrics`, `choose_threshold` | AP, ROC-AUC, Brier, cutoff grid and assumed cost |
| Uncertainty | [src/validation_analysis.py](../src/validation_analysis.py), `compare_validation` | Paired score differences on fixed validation rows |
| Explainability | [src/explainability.py](../src/explainability.py), `contributions` | Raw-feature permutation SHAP and sensitivity fallback |
| Online scoring | [src/predict.py](../src/predict.py), `Predictor` | Trusted local Joblib load, inference and response fields |
| Schema and API | [api/schemas.py](../api/schemas.py), [api/main.py](../api/main.py) | JSON validation, version, inference and monitoring routes |
| Dashboard | [app.py](../app.py) | API client, prediction and monitoring pages |
| Operations | [src/launch.py](../src/launch.py), [src/monitoring.py](../src/monitoring.py) | Local ports, process health, binned drift and missingness |
| Evidence | [tests/test_pipeline.py](../tests/test_pipeline.py), [evaluation JSON](../reports/metrics/evaluation.json) | Reproducible assertions and measured results |

Follow a prediction in this order. The API parses a customer object, converts it to the allowlisted DataFrame, runs the serialized pipeline's `predict_proba`, applies the validation cutoff, updates the monitoring window, and returns probability, label, risk category, model version and scoring latency. `/predict-batch` preserves row order and accepts up to 1,000 customers. `/explain` adds the background score, signed contributions and retention actions. See the [beginner guide](BEGINNER_GUIDE.md) for the data-to-API walkthrough.
