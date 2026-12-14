# Project walkthrough

## Two-minute explanation

I built RetainIQ ML to turn an IBM telco churn demonstration dataset into a reproducible customer retention workflow. I start by validating the schema and inspecting missing charges, churn prevalence and churn rates by tenure, contract and payment method. With an imbalanced outcome, I compare six candidates by average precision so that ranking churners is central to the evaluation.

I use stratified train, validation and test partitions. Each candidate tunes inside the training split with a pipeline containing its own imputers, encoders and optional scalers. Validation average precision picks the classifier, and a separate validation sweep chooses a threshold that balances outreach and missed-churn costs. I report final discrimination, classification metrics, Brier score and the reliability curve on the held-out test set.

The fitted pipeline is saved with the model version, dataset hash, explanation background and drift reference. FastAPI uses it for both single and batch scoring. Streamlit supports segment analytics, prediction exports and configurable retention scenarios. Permutation SHAP explains what the model used, in probability units. The intervention suggestions are transparent rules that would need experiments to establish business impact.

MLflow records experiments, and automated tests check that API probabilities agree with direct inference and that changing held-out labels cannot affect model or threshold choice. The monitoring endpoint shows feature shifts, score distributions and scoring latency in a local rolling window.

## Five files to study

| File | What to trace |
| --- | --- |
| `src/train.py` | Follow the stratified split, bounded four-fold search, validation model and threshold decisions, then the single final test evaluation and version publication. |
| `src/preprocessing.py` | Track how raw rows become engineered, imputed and encoded features. The pipeline contains all fitted transformers so each CV split and serving request use the correct state. |
| `src/explainability.py` | Follow independent masking over raw input columns. Each perturbed row is scored by the same fitted pipeline, which allows derived inputs to update. The fallback isolates one replacement at a time. |
| `api/main.py` | See model initialization, readiness and request validation, then follow the route into `src/predict.py` for scoring, thresholding and monitoring. |
| `app.py` | Trace the six dashboard sections. Individual explanations and batch scoring use FastAPI. Aggregate scenarios use the high-risk cohort and adjustable retention assumptions. |

## Reproduce the demo

Run EDA and training, then launch FastAPI and Streamlit using the README. Review model performance and explanation summaries. Submit an individual prediction, upload the provided cohort sample in the Batch view and export the results. Scoring the IBM cohort in Overview populates the local monitoring window for a demonstration.
