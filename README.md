# RetainIQ ML

[![Tests](https://github.com/Rohan08125/retainiq-ml/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Rohan08125/retainiq-ml/actions/workflows/tests.yml)

**Explainable customer churn prediction and reproducible ML deployment**

RetainIQ ML ranks IBM sample customers by churn probability, assigns outreach tiers, explains individual scores and lets a retention analyst compare segments and campaign scenarios. It covers data validation, model selection, probability evaluation, serving and monitoring with a CPU-only workflow.

![RetainIQ ML dashboard showing churn counts and contract-level churn rates](docs/screenshots/dashboard.png)

## Project highlights

- Benchmarked six classifiers on 7,043 IBM Telco sample customers using fold-local preprocessing and a separate holdout.
- Served versioned churn probabilities, batch scores, and signed SHAP explanations through FastAPI and Streamlit.
- Logged reproducible experiments in MLflow and demonstrated missingness and drift monitoring with simulated traffic.

## Architecture

```mermaid
flowchart LR
    IBM[IBM Telco sample] --> V[Validate and hash]
    V --> E[EDA and cohort reports]
    V --> S[Stratified train, validation and test]
    S --> C[Four-fold pipeline CV]
    C --> D[Validation model and cutoff selection]
    D --> T[Locked model evaluated on test]
    T --> A[Versioned pipeline and reports]
    T --> L[Local MLflow]
    A --> API[FastAPI]
    API --> M[Process-local drift and latency]
    API --> UI[Streamlit dashboard]
    E --> UI
```

The unchanged IBM sample contains 7,043 customers and 21 columns. It represents a fictional telecom business. Its ID stays available for cohort display and is excluded from model inputs. IBM supplies the data and upstream license. [Source](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) · [Data dictionary](docs/DATA_DICTIONARY.md)

<!-- benchmark-start -->
## Measured results

Dataset split: **4,225 training**, **1,409 validation**, **1,409 test** customers. Seed 42.

EDA found **1,869 churners (26.54%)**, **11 blank total charges** and **0 exact duplicates**. Observed churn was 42.7% for month-to-month contracts and 2.8% for two-year contracts, 47.4% at 0–12 months and 9.5% at 49 months or more. Electronic check users had a 45.3% observed churn rate. These comparisons describe the cohort.

### Candidate comparison on validation

Training CV AP comes from four folds within the training partition. All remaining columns use the validation partition. Accuracy, precision, recall, and F1 use a cutoff of 0.50.

| Model | Training CV AP | Validation AP | Validation ROC-AUC | Validation accuracy | Validation precision | Validation recall | Validation F1 | Validation Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 0.265 | 0.265 | 0.500 | 0.735 | 0.000 | 0.000 | 0.000 | 0.195 |
| Logistic Regression | 0.667 | 0.647 | 0.837 | 0.803 | 0.664 | 0.524 | 0.586 | 0.138 |
| Decision Tree | 0.615 | 0.601 | 0.821 | 0.779 | 0.597 | 0.519 | 0.555 | 0.145 |
| Random Forest | 0.672 | 0.646 | 0.838 | 0.796 | 0.664 | 0.471 | 0.551 | 0.137 |
| Gradient Boosting | 0.671 | 0.647 | 0.839 | 0.801 | 0.667 | 0.497 | 0.570 | 0.137 |
| XGBoost | 0.673 | 0.648 | 0.839 | 0.803 | 0.669 | 0.508 | 0.578 | 0.137 |

XGBoost ranked first under the predefined rule of highest validation average precision. It performed comparably to logistic regression, random forest, and gradient boosting. Its validation AP lead over logistic regression was 0.000253, and all three paired bootstrap intervals spanned zero. [Validation comparison](reports/metrics/validation-ap-bootstrap.csv)

### Held-out test results for the selected model

**Held-out XGBoost** at threshold **0.21** achieved ROC-AUC **0.844**, average precision **0.665** and Brier score **0.136**. Accuracy was 0.713, precision 0.476, recall 0.832 and F1 0.606. Counts were 693 true negatives, 342 false positives, 63 false negatives and 311 true positives. The hypothetical test scenario cost was $13.74 per customer.

**Permutation SHAP** ranked Contract, tenure, InternetService, OnlineSecurity and MonthlyCharges highest by mean absolute probability contribution in the validation explanation sample.

[Validation CSV](reports/metrics/validation.csv) · [Test CSV](reports/metrics/test.csv) · [Full report](reports/metrics/evaluation.json) · [Run metadata](reports/metrics/model_metadata.json)

![Measured model curves](reports/figures/model-curves.png)

![Signed feature contributions](reports/figures/explanation-summary.png)
<!-- benchmark-end -->

## Validation threshold trade-off

The cutoff of **0.21** minimized validation scenario cost across the tested thresholds, using $20 per outreach and $100 per missed churner. At 0.21, validation recall was 83.96% and assumed cost was $13.48 per customer. At 0.50, recall was 50.80% and assumed cost was $17.09 per customer. The approximately $3.61 per-customer decrease is a **hypothetical scenario estimate** based on those assumptions. Realised savings and intervention effectiveness require an outcome study.

![Validation precision, recall, and hypothetical cost per customer across decision thresholds](reports/figures/threshold-tradeoff.png)

## Modeling decisions

- Features include estimated spend per tenure month, service count, tenure group and a month-to-month indicator. The pipeline median-imputes numerical values, encodes categories and standardizes numerical values for logistic regression.
- Stratified training folds fit their own preprocessing. Randomized search tries up to eight settings per candidate using average precision. Class weighting is searched where supported. Synthetic oversampling was omitted to preserve fold distributions and avoid interpolating categorical indicators.
- Validation average precision selects the model because a useful outreach list should concentrate churners. Validation also selects the cutoff by minimizing assumed cost of $20 per outreach plus $100 per missed churner. Classification metrics for candidate comparison use 0.50. The selected model's test metrics use the frozen cutoff.
- Test Brier score and reliability curves assess probability quality. No post-fit calibrator is applied. The selected pipeline remains trained on the 60% partition.
- Permutation SHAP estimates signed probability contributions using training backgrounds. A one-feature reference sensitivity method is available if SHAP cannot run. The attributions describe the prediction and independent masking can create uncommon combinations.
- Campaign scenarios use a distinct, adjustable economic model. Expected retained customers = sum of scores × assumed success. Estimated net value = expected retained × lifetime value − outreach count × cost. Monthly revenue exposure = sum of score × monthly charges. These calculations rely on score calibration and intervention assumptions.

## Run locally

Use Python 3.11 and run commands from the repository root. The IBM CSV is included. Run the download command if you need to restore it.

**Windows PowerShell**

If the virtual environment and model are already present, launch both services from the repository root:

```powershell
.\Start-RetainIQ.cmd
```

Keep that terminal open. For a fresh checkout, open PowerShell in the repository root and run the setup below before launching.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m pytest -q
```

To launch manually, change to the project directory in each of two PowerShell terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 18002
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 18503
```

**Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.eda
python -m src.train
python -m pytest -q
```

Launch both services with `python -m src.launch`, or run these commands in separate terminals with the virtual environment active:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 18002
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 18503
```

Open the [dashboard](http://127.0.0.1:18503), [Swagger UI](http://127.0.0.1:18002/docs) or [health endpoint](http://127.0.0.1:18002/health). Create a batch CSV from the UI template. To try monitoring, score the public cohort in Overview and open Monitoring. Demo requests populate the same process-local window. To inject a clearly simulated shift, run `python -m src.monitoring_demo` against a freshly started API.

Both launchers default to API port 18002 and dashboard port 18503. Set the port environment variables from [.env.example](.env.example) in your shell to override them, or pass `--api-port` and `--dashboard-port` to the launcher. Compose reads the port settings from the environment or its local `.env` file.

## Docker

```bash
docker compose --profile tools run --rm train
docker compose up --build api dashboard
```

Optional data restoration uses `docker compose --profile tools run --rm train python -m src.data_loader download`. Compose publishes the API on 18002 and the dashboard on 18503 by default. Container ports remain 8000 and 8501. The dashboard calls the API at `http://api:8000` inside Compose. Use the same container environment for training and serving.

## API

| Endpoint | Purpose |
| --- | --- |
| GET /health | Service and model readiness |
| GET /model-info | Model version, threshold and dataset hash |
| POST /predict | One customer score and outreach tier |
| POST /predict-batch | Scores for 1–1,000 customers in input order |
| POST /explain | Score, signed contributions and suggested outreach |
| GET /metrics | Validation and holdout results, curves and example explanations |
| GET /monitoring | Recent score distribution, drift, missingness and latency |

Single requests take the full 19-feature customer object. Batch requests take `{"customers": [...]}`. Send explicit `null` for unknown values. See Swagger for field definitions. The API returns 422 for validation failures and 503 for inference routes before a model is available.

```python
import httpx
from src.config import DATA
from src.data_loader import load_data
from src.predict import validate_batch

customer = validate_batch(load_data(DATA)[0].head(1))[0]
response = httpx.post("http://127.0.0.1:18002/predict", json=customer.model_dump())
response.raise_for_status()
print(response.json())
```

## Retrain and inspect runs

- `python -m src.data_loader download` restores the pinned IBM CSV and checks its SHA-256.
- `python -m src.eda` refreshes EDA JSON and figures. The EDA and experiment notebooks provide guided explorations.
- `python -m src.train` writes validation CSV, test CSV, evaluation JSON, figures and a versioned model bundle. Use `--iterations 1` for a smoke run and restart the API after retraining. Keep the default budget for benchmark reproduction.
- `python -m mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000` opens local tracking. View candidate settings and metrics, and the winning model artifact. [MLflow UI](http://127.0.0.1:5000)
- Offline QA fallback uses `python -m src.data_loader fixture` and `python -m src.train --synthetic --iterations 1 --no-tracking`. Fixture metrics and models live in separate directories and never replace the IBM model pointer.

## Limitations and next experiments

The IBM sample provides no timestamped out-of-time evaluation. A real deployment would require checking feature timing, cohort representativeness, probability calibration and group performance. Correlation and SHAP identify predictive associations. Outreach rules need a controlled experiment to establish lift. The dashboard's displayed risk tiers and scenarios depend on its threshold and assumptions. The monitoring demo uses a per-process window and unlabeled observations. A shared deployment would need durable telemetry, a secure model registry, access controls and labeled outcomes. Docker configuration is included for local reproduction.

## Technical documentation

[Architecture](docs/ARCHITECTURE.md) · [Beginner guide](docs/BEGINNER_GUIDE.md) · [Code map](docs/CODE_MAP.md) · [Verification record](docs/VERIFICATION.md) · [Final release report](docs/FINAL_RELEASE_REPORT.md) · [Model performance screenshot](docs/screenshots/model-performance.png)

Project code is MIT-licensed. The [IBM data license](data/raw/LICENSE-IBM.txt) accompanies the public sample.

## AI-assisted development

OpenAI Codex assisted with implementation, tests, documentation, and repository setup. The benchmark results and screenshots come from executed project runs. The [verification record](docs/VERIFICATION.md) documents the checks and their limitations.
