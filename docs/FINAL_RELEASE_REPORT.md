# RetainIQ ML final release report

**Status:** verified as a local portfolio release on Windows with Python 3.11.9. Docker build and execution require a host with Docker. The audit reproduced the existing six-model benchmark in an isolated output directory. The released model and its cutoff were preserved. The isolated rerun is version `20261214T135522Z-16320c9c-b7d78e`. The reproduced validation metrics, cutoff trade-offs, holdout metrics, curves and SHAP values matched the published report within absolute tolerance 1e-9.

## Dataset and methodology

The IBM Telco Customer Churn sample contains **7,043 rows and 21 columns**, with 1,869 churn labels and 5,174 non-churn labels. There were 11 blank total-charge values and no exact duplicates. The bundled source hash is `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. The earlier release download and this audit's loader matched that hash. The bundled upstream license was verified byte for byte in the release audit. Project code uses MIT and the IBM source repository supplies Apache 2.0 terms. [IBM CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) · [IBM license](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE) · [Data dictionary](DATA_DICTIONARY.md)

- [Data loading](../src/data_loader.py) validates schema and domains, rejects conflicting IDs and normalizes blank charges. [Feature engineering](../src/feature_engineering.py) builds row-level service count, monthly spending, tenure bands and contract flag. Only the 19 allowlisted raw features enter the pipeline. The identifier and outcome stay outside it.
- [Training](../src/train.py) uses a stratified 4,225 / 1,409 / 1,409 train / validation / test split, seed 42. Within training, four stratified folds compare up to eight hyperparameter configurations per searched model. [Preprocessing](../src/preprocessing.py) puts imputation, encoding and logistic scaling inside the fitted pipeline.
- Positive prevalence is about 26.5%. The search considers balanced weights for logistic regression, the tree and the random forest, and fixed positive-class weight candidates for XGBoost. Average precision is the selection metric. No oversampling is used.
- Validation ranked the six fitted candidates and supplied the cutoff. The test set was scored only with the chosen pipeline and frozen cutoff. Tests cover fold-local fitting and show that changing holdout labels leaves the winner and cutoff unchanged.
- No leakage was identified in the implemented pipeline. The source lacks prediction timestamps, so operational feature availability and temporal generalization remain unverified.

## Reproduced results

| Model | Training CV AP | Validation AP | Validation ROC-AUC | Validation Brier |
| --- | ---: | ---: | ---: | ---: |
| Dummy | 0.265325 | 0.265436 | 0.500000 | 0.194980 |
| Logistic regression | 0.667412 | 0.647325 | 0.836864 | 0.137848 |
| Decision tree | 0.614971 | 0.600616 | 0.820973 | 0.145346 |
| Random forest | 0.672027 | 0.646496 | 0.837856 | 0.137350 |
| Gradient boosting | 0.670899 | 0.647329 | 0.839341 | 0.137122 |
| **XGBoost** | **0.673137** | **0.647577** | 0.839185 | 0.137251 |

XGBoost won by the predefined validation AP rule. Its held-out metrics were ROC-AUC **0.844469**, AP **0.665178**, recall **83.16%**, precision **47.63%**, accuracy **71.26%**, F1 **0.605648**, and Brier score **0.135654**. The frozen cutoff was **0.21**. [Evaluation JSON](../reports/metrics/evaluation.json)

| Actual / predicted on test | No churn | Churn |
| --- | ---: | ---: |
| No churn | 693 | 342 |
| Churn | 63 | 311 |

### How much does the winner matter?

| XGBoost minus comparator | Validation AP difference | Paired bootstrap 95% percentile interval |
| --- | ---: | ---: |
| Logistic regression | +0.000253 | [−0.020121, +0.021989] |
| Random forest | +0.001081 | [−0.013378, +0.012904] |
| Gradient boosting | +0.000249 | [−0.006546, +0.006731] |

The 2,000 paired bootstrap draws resample positive and negative validation rows independently with replacement and use the same sampled rows for each model. The selected hyperparameters were refitted on training only. These are descriptive, marginal intervals conditional on the fixed fit and split. They omit training variability and do not adjust for selecting the winner on the same validation set or for multiple comparisons.

All intervals span zero. Gradient boosting had a slightly better validation ROC-AUC and Brier score. Logistic regression had nearly the same validation AP, with a simpler model to explain and maintain. The observed gains alone provide little justification for additional model complexity. XGBoost remains the released benchmark because it reproduced the predefined selection rule. [Bootstrap CSV](../reports/metrics/validation-ap-bootstrap.csv) · [Reproduce the comparison](../src/validation_analysis.py)

## Interpretation and operating threshold

| Validation cutoff | Precision | Recall | Assumed cost / customer |
| --- | ---: | ---: | ---: |
| 0.10 | 39.77% | 92.51% | $14.34 |
| 0.20 | 47.60% | 84.76% | $13.50 |
| **0.21** | **48.31%** | **83.96%** | **$13.48** |
| 0.30 | 52.68% | 76.20% | $14.00 |
| 0.50 | 66.90% | 50.80% | $17.09 |
| 0.75 | 85.94% | 14.71% | $23.55 |

The validation objective is ($20 × flagged customers + $100 × missed churners) / N. At 0.21 the policy flagged 650 validation customers and missed 60 of 374 churners. At 0.50 it flagged 284 and missed 184. Under the assumed loss, the extra contacts cost less than the penalty for the additional misses. The $0.014 per-customer difference between 0.20 and 0.21 shows how flat the empirical minimum is nearby. The cutoff was frozen before holdout scoring. The cost difference is a scenario calculation. It measures neither realised savings nor the incremental effect of contacting customers.

![Validation precision, recall and assumed cost by threshold](../reports/figures/threshold-tradeoff.png)

[Confusion matrix](../reports/figures/test-confusion.png) · [ROC, precision–recall and test reliability curves](../reports/figures/model-curves.png)

The ROC and precision–recall curves summarize ranking across thresholds. The reliability plot compares mean predicted probability with observed label rate in up to ten quantile bins. Brier score averages squared probability errors and reflects calibration and discrimination. XGBoost used its fitted probabilities without a post-fit calibrator.

### SHAP

Global mean absolute permutation SHAP ranked contract, tenure, internet service, online security and monthly charges highest. In one saved high-risk validation example, a background probability of 0.266762 became 0.907687 after signed contributions. Tenure contributed +0.290660, contract +0.105165 and internet service +0.047506. The live API example also reproduced the predicted probability when its signed contributions were added to its baseline. These are predictive attributions, conditional on the trained model and the background sample. They do not establish causal effects. [SHAP summary](../reports/figures/explanation-summary.png) · [Individual examples](../reports/metrics/evaluation.json)

## Engineering verification

| Check | Outcome |
| --- | --- |
| Persistence | The released and rerun pipelines loaded successfully and returned identical probabilities on all 7,043 source rows. The released version is `20261212T164114Z-16320c9c-1d3453`. |
| MLflow | Verified six runs, the dataset hash, and XGBoost's held-out metric and saved pipeline artifact in the isolated rerun. |
| FastAPI | Service on port 18002 returned readiness, model version, metrics, monitoring, OpenAPI and prediction responses. A 1,000-row ordered batch matched the reloaded estimator. Malformed input and a 1,001-row batch returned 422. |
| Streamlit | Service on port 18503 returned HTTP 200. All six sections rendered successfully in AppTest, including cohort scoring, the retention scenario and the individual explanation form. |
| Simulated monitoring | A 1,000-row reference-like window raised no flags. Replacing it with 1,000 rows with altered contract and monthly charges, and missing total charges, flagged Contract, MonthlyCharges, TotalCharges and the score distribution. Total-charge missingness moved from 0.1% to 100%. These were simulated local requests. |
| Testing | 13 Pytest tests passed. Tests include checksum rejection, fold-local preprocessing, holdout isolation, threshold tie handling, SHAP additivity, artifact reload, ordered scoring and drift. |
| Repository | Public dataset attribution retained. Git excludes local environments, audit logs and representative secret files. A scan of eligible files found no common credential signatures. Docker uses a build-context allowlist and explicitly admits `.env.example`. Ignore rules and common credential signatures were checked against first-commit candidates in an isolated Git repository. |
| Docker | Compose and the Docker context rules passed static checks. Host ports 18002 and 18503 map to container ports 8000 and 8501. The dashboard uses `http://api:8000` internally. Docker CLI and Engine were unavailable for build and runtime verification. |

[Dashboard screenshot](screenshots/dashboard.png) · [Model performance screenshot](screenshots/model-performance.png)

## Exact startup commands

Run from the repository root. For a fresh Windows checkout with Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.validation_analysis
.\Start-RetainIQ.cmd
```

With an existing model and environment, run only the launcher. On Linux with a trained model and the virtual environment active, run `python -m src.launch`. Open the [dashboard](http://127.0.0.1:18503/) or [Swagger API](http://127.0.0.1:18002/docs). [Cross-platform and Docker setup](../README.md)

## Known limitations

- The sample represents a fictional telecom business and lacks timestamps and subsequent intervention outcomes. The benchmark does not estimate future production performance or realised retention savings.
- Bootstrap intervals describe validation-row uncertainty for the fixed fits, with no correction for model selection. Threshold optimization depends on assumed costs. Static drift thresholds and an in-memory 1,000-row window are for demonstration.
- The controlled monitoring test injects new observations locally. No production monitoring, intervention deployment or realised outcome was measured.
- SHAP and plotting dependencies may emit deprecation warnings. A deployment would need independent dependency and operational security verification. The current workspace has no Git history to audit.

## Verified resume bullets

- Benchmarked six classifiers on 7,043 IBM Telco rows using fold-local preprocessing and stratified model selection. XGBoost achieved **0.844 ROC-AUC**, **0.665 AP** and **83.2% recall** on 1,409 held-out customers.
- Served a versioned XGBoost model through FastAPI and Streamlit, verified **1,000 batch predictions** against direct inference, and validated permutation SHAP, MLflow tracking and controlled missingness and distribution drift.

## GitHub release checklist

- [x] Use consistent RetainIQ ML naming and portable setup commands.
- [x] Verify the public dataset checksum and include upstream attribution and licensing.
- [x] Verify evaluation, threshold and explanation artifacts and their documentation links.
- [x] Run the benchmark, automated suite and local API and dashboard smoke tests.
- [x] Capture and inspect screenshots of the live dashboard and model performance page.
- [x] Check Git exclusions, the Docker build context and the environment template.
- [ ] Build and run Docker Compose on a Docker-capable host.
- [ ] Review the first staged commit and publish or tag the GitHub release.

[Beginner guide](BEGINNER_GUIDE.md) · [Code map](CODE_MAP.md) · [50 interview Q&As](INTERVIEW_GUIDE.md) · [Two-minute pitch](PROJECT_PITCH.md) · [Resume bullets](RESUME_BULLETS.md)






