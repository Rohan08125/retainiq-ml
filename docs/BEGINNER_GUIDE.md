# RetainIQ ML beginner guide

## 1. From a customer row to a prediction

The [IBM Telco sample](DATA_DICTIONARY.md) is a table of 7,043 fictional customers. In supervised learning, each labeled example consists of a feature vector x and an outcome y. Here y is 1 for churn and 0 otherwise. The model learns a score for a new x, then an outreach policy converts that score to an action.

1. [data_loader.py](../src/data_loader.py) checks the 21 column names and value domains, rejects conflicting IDs, converts blank total charges to missing values, and hashes the source bytes. [eda.py](../src/eda.py) summarizes the sample.
2. [train.py](../src/train.py) selects the 19 feature columns, excluding the identifier and outcome. It creates 4,225 training, 1,409 validation, and 1,409 test rows. Stratification keeps positive prevalence near 26.5% in each partition.
3. [feature_engineering.py](../src/feature_engineering.py) adds spending per month, service count, an indicator for month-to-month contracts, and tenure bins. For example, a customer with 14 months of tenure and $700 in total charges has $50 of derived monthly spending. Zero tenure produces a missing ratio.
4. [preprocessing.py](../src/preprocessing.py) learns numeric medians and categorical encodings within each training fold. Logistic regression also scales numeric columns. If a fold's median tenure is 20, a missing validation tenure receives 20 even if validation has a different median.
5. Four stratified training folds compare candidate hyperparameters using average precision. Entire pipelines are cloned and fitted inside the folds. A fresh validation partition compares the best configurations and selects the operating cutoff. The frozen winner is scored on the holdout.
6. Joblib saves the fitted preprocessing and model, version, monitoring reference and explanation background. [MLflow](../src/train.py) records the settings, model metrics, artifact and data hash. [FastAPI](../api/main.py) validates a JSON body and calls [predict.py](../src/predict.py), which applies the same pipeline and cutoff. [Streamlit](../app.py) sends requests to the API and displays the results.

Leakage occurs when data observed after the decision, targets, or held-out statistics affect training or model selection. An identifier can also let a flexible model memorize rows. Random stratification demonstrates generalization within this sample. With dated production data, check that every input existed at scoring time and use an out-of-time holdout.

## 2. How the classifiers learn

- **Dummy** scores everyone with the training prevalence. Its average precision equals the positive prevalence in the evaluated sample and supplies a ranking baseline.
- **Logistic regression** computes a linear score z = w·x + b and applies σ(z) = 1/(1 + exp(−z)). Solving p = σ(z) gives log(p/(1−p)) = z. A coefficient of ln(2) doubles the conditional odds for a one-unit feature increase, holding other features fixed.
- **Binary log loss** is −[y log(p) + (1−y) log(1−p)]. If y = 1, predicting 0.9 costs about 0.105 and predicting 0.1 costs about 2.303. A regularized fit also penalizes large weights, for example with λΣw². In scikit-learn, a smaller logistic C increases regularization.
- **Decision trees** split a population into purer child groups. Gini impurity is 1−Σpₖ². A node with two churners among eight customers has impurity 0.375. A split into two equal groups with churn shares 0.5 and 0 has weighted impurity 0.25 and gain 0.125. Depth and minimum leaf size constrain overfitting.
- **Random forests** use bagging. Each tree sees a bootstrap sample and considers random feature subsets, then predictions are averaged. If trees are imperfectly correlated, averaging reduces variance.
- **Gradient boosting** adds small trees in sequence to reduce the objective. For log loss in logit space, a negative gradient for one point is y−p. A positive customer with p = 0.2 has residual 0.8, so subsequent trees can raise its score.
- **XGBoost** uses first and second derivatives to approximate objective improvement, regularizes tree structure and leaf weights, and uses quantized histogram splits here. The learning rate shrinks each tree update. Depth and sampling help control variance.

Bias is systematic error due to limited model flexibility. Variance is sensitivity to which rows happen to be sampled. A stump can have high bias, while a deep tree can chase noise and have high variance. Compare out-of-fold metrics and learning curves before adding complexity. Churn is the minority class, so the benchmark compares against a prevalence baseline, searches weighting options where supported, and scores ranking with AP. A class weight changes the loss and may change calibration.

## 3. Evaluate scores and decisions

Using the frozen cutoff on 1,409 test rows, the model produced 311 true positives (TP), 342 false positives (FP), 63 false negatives (FN), and 693 true negatives (TN). Precision TP/(TP+FP) was 47.6%. Recall TP/(TP+FN) was 83.2%. F1 = 2PR/(P+R) was 0.606.

- **ROC-AUC** measures ranking across positive-negative pairs, with half credit for ties. A ROC curve plots recall against FP/(FP+TN).
- **Average precision** sums precision weighted by recall increments as the score threshold moves. It focuses on the ranked positive class and is sensitive to prevalence.
- **Calibration** asks whether a group scored near 0.30 actually churns about 30% of the time. Reliability curves compare observed label rates with mean scores in score bins. Brier score is mean (p−y)². A prediction of 0.8 for y = 1 contributes 0.04. Brier also reflects discrimination.
- **Threshold optimisation** minimizes (20 × flagged + 100 × missed churners)/N on validation. A lower threshold usually flags more people and misses fewer churners. At 0.21 the validation cost is lower than at 0.50 under those assumptions. The scores are used as learned, with no additional calibration model.

[Threshold chart](../reports/figures/threshold-tradeoff.png) · [Confusion matrix](../reports/figures/test-confusion.png) · [ROC, PR, and reliability curves](../reports/figures/model-curves.png)

## 4. Explain, serve, and monitor

Permutation SHAP in [explainability.py](../src/explainability.py) estimates how features move the score from a background baseline. Suppose the baseline is 0.25 and contributions are +0.12, +0.08, and −0.05. The resulting score is 0.40. Global importance averages absolute contributions while a local explanation preserves signs. Correlated inputs can share credit, and the background and masking choices affect attribution. Predictive attribution alone cannot establish an intervention effect.

The API checks inputs and serves a specific model version. MLflow records experiment evidence. Monitoring summarizes recent request inputs using Jensen–Shannon divergence on fixed training bins and separately measures missingness. A shift in monthly charges can trigger a flag with no outcome labels. Proving the model degraded requires later outcomes. The retention scenario applies stated unit costs and assumed effectiveness, with no realised savings evidence.

## 5. Five hands-on exercises

Keep the published benchmark intact. Make changes in a copy or use synthetic fixtures and fresh output paths.

1. **Trace a transformation.** In [test_pipeline.py](../tests/test_pipeline.py), add a fixture row with 10 months and $450 total charges. Assert the derived value is $45, then test a zero-tenure row.
2. **Protect a fold.** In the existing cross-validation test, insert a deliberately extreme value only in one fold's validation indices. Assert the training-fold imputer still learns its original median.
3. **Change a business assumption.** On a toy label/score array, adapt [choose_threshold](../src/evaluate.py) in an experiment to accept a contact cost. Check whether doubling that cost changes selected outreach volume. Leave the release cutoff intact.
4. **Check scoring parity.** Extend the XGBoost persistence test with a nullable field and confirm one-row and batch probabilities agree after reloading the same pipeline.
5. **Inject missingness.** Adapt [monitoring_demo.py](../src/monitoring_demo.py) to compare a fresh reference-like batch and one with missing total charges. Record the rolling-window flag and missing-rate delta, then explain why sample size and previous traffic matter.

[Code map](CODE_MAP.md) · [50 interview questions](INTERVIEW_GUIDE.md) · [Two-minute pitch](PROJECT_PITCH.md)
