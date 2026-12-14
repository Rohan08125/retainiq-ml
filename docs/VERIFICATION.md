# Verification record

The [final release report](FINAL_RELEASE_REPORT.md) contains the newer benchmark, validation uncertainty analysis, and smoke checks.

## Release audit on 14 December 2026

The original benchmark was reproduced on Windows with Python 3.11.9 and the pinned IBM Telco sample. The audit used seed 42, the default eight-candidate search budget where the search space permitted it, and different output directories for the rerun. The released model remains `20261212T164114Z-16320c9c-1d3453`. The isolated reproduction is `20261214T134239Z-16320c9c-88b490`. [Released run metadata](../reports/metrics/model_metadata.json)

| Check | Observed result |
| --- | --- |
| Dataset and attribution | Re-downloaded 7,043 rows by 21 columns. SHA-256 matched the pinned digest. The bundled Apache 2.0 license matched the upstream license byte for byte. |
| EDA | Re-ran successfully and generated all four EDA figures. Verified 1,869 churners and 5,174 non-churners. |
| Benchmark | All six models completed. Validation metrics, selected hyperparameters, holdout metrics, curves, cutoff tradeoffs, and explanation values matched the prior report within an absolute tolerance of 1e-9. Training time and version IDs vary by run. |
| Data separation | Verified disjoint train, validation, and test partitions. A label-flip test on the holdout preserved the selected model and cutoff. Cross-validation tests confirmed each fitted imputer used its fold's training median. |
| Model persistence | The released and reproduced XGBoost bundles loaded successfully and gave identical probabilities across all 7,043 input rows. |
| Automated tests | 12 passed. Coverage includes feature derivations, checksum rejection, fold-specific fitting, API validation, prediction parity, SHAP additivity and drift. |
| SHAP | Permutation SHAP ran in training and through the live API. The live example's baseline and signed contributions summed to its XGBoost probability with zero observed error. |
| MLflow | Six runs in the isolated experiment. Verified its dataset hashes, training times, selected XGBoost test metrics, and the saved pipeline artifact. |
| Live FastAPI | Windows launcher started from System32 on port 18002. Readiness, model info, Swagger, metrics, monitoring, single prediction, batch prediction and explanation responded. All 1,000 ordered batch probabilities matched the reloaded pipeline. A batch of 1,001 and an invalid single request returned HTTP 422. |
| Live Streamlit | Server on port 18503 returned HTTP 200. Automated rendering covered all six sections, cohort scoring, scenario metrics, and the individual explanation form. |
| Drift monitoring | Reference traffic raised no flags. A simulated shift flagged total-charge missingness in the rolling window. Automated checks also covered numerical and categorical drift. |
| Repository and secrets | Verified 21 relative Markdown targets and scanned 58 Git candidate files for common credential signatures. The scan found zero matches. An isolated Git repo confirmed the ignore rules blocked 14 representative private paths and allowed the example environment file. |
| Docker | Checked the Docker allowlist and Compose YAML, including loopback ports 18002 and 18503, container ports 8000 and 8501, and the internal API URL. Docker CLI and Engine were unavailable, so build and container execution remain unverified. |

The release measurements in the README remain supported by the rerun. The holdout contains 1,409 customers. At cutoff 0.21, XGBoost achieved ROC-AUC 0.844469, average precision 0.665178, and Brier score 0.135654. The confusion matrix was 693 true negatives, 342 false positives, 63 false negatives, and 311 true positives. [Full evaluation](../reports/metrics/evaluation.json)

The pinned SHAP and plotting dependencies emitted deprecation warnings. Both notebook code paths executed during the original verification. Browser screenshot and manual browser file-upload testing remain outside this release audit. Local checks provide no production performance estimate, and the secret scan covers common signatures in files eligible for a first commit. The workspace has no Git history to audit.



