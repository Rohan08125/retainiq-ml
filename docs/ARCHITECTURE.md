# Architecture

## Offline execution

`src.data_loader` checks the raw schema, deduplicates exact rows, rejects conflicting customer identifiers, converts blank charges and hashes the original bytes. `src.eda` builds a report and charts. EDA describes the published sample. Training uses a fixed feature set and a reproducible stratified 60/20/20 split.

`src.train.select` sees train and validation data only. Each randomized search performs four-fold stratified cross-validation on train, fitting its full preprocessing pipeline separately in every fold. The top validation average precision determines the candidate. Validation scores also set its business threshold. The locked pipeline, trained on the 60% partition, is evaluated once on the 20% holdout.

`src.train` writes versioned model bundles containing the fitted Joblib pipeline, training background, binned monitoring reference, metadata and evaluation JSON. It publishes the model pointer after export. A running service uses the version loaded on startup. Serialize retraining commands when refreshing the shared report directory.

## Online execution

Streamlit acts as an HTTP client. FastAPI validates the JSON contract and delegates scoring to `Predictor`. The same preprocessing and model used in training handle single and batch predictions. The explorer exposes signed probability SHAP values. A fallback measures the change from replacing one field with its typical training value. Fallback contributions are non-additive.

High risk begins at the decision cutoff, medium risk begins at half that cutoff and low risk covers the rest. These are business rules for prioritization. Suggestions branch on contract, tenure and support coverage. They require controlled intervention studies to estimate incremental impact.

## Observability

MLflow stores local runs with dataset hash, seed, feature configuration, hyperparameters, training duration, validation results and the winner's held-out metrics and artifact. Model builds use immutable version directories and a current pointer.

The service monitors a rolling 1,000-customer window in memory and begins drift checks at 30 records. Reference numerical and score distributions use training quantile boundaries. Categorical values and missing values become frequency bins. Jensen–Shannon divergence is bounded by 0 and 1 with base 2. A flag means divergence or absolute missing-rate change meets the configured threshold. Sensitivity depends on binning, window size and sample variability. The score histogram detects output shifts without labels. Labeled outcomes are needed to measure live performance. P95 latency reflects model scoring time per customer in a batch, in milliseconds. Monitoring retains bin indices and allowlisted categories, without request JSON or customer IDs. Each process resets its own counters on restart.

## Deployment boundary

Local demo services bind to localhost through Docker Compose. Load Joblib artifacts only from the model directory you control and populate through local training. File path checks do not sandbox deserialization. To operate a shared service, add authentication, request limits, access controls, artifact signing and durable aggregated metrics.
