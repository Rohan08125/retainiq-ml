# RetainIQ technical interview guide

Use the [project walkthrough](PROJECT_WALKTHROUGH.md) for the two-minute explanation.

## 1. What is the supervised learning target?

The target is a binary Churn label, encoded as one for Yes. The classifier estimates P(Churn = 1 | observed customer attributes) for the IBM cohort. A meaningful operational model additionally needs a prediction timestamp, an outcome window and features as of that timestamp.

## 2. How does logistic regression turn a feature vector into a probability?

It models log[p/(1 − p)] as a linear function of engineered inputs. The sigmoid maps the linear score to the unit interval. The model minimizes penalized log loss, which rewards accurate probability assignments and penalizes confident errors.

## 3. How do you interpret a logistic coefficient?

A one-unit increase in a transformed feature multiplies the conditional odds by exp(coefficient), with the other model inputs held fixed. Scaling affects the size of that unit and one-hot categories plus regularization affect the baseline. Correlated inputs and observational data limit substantive interpretation.

## 4. Why scale features for logistic regression?

Standardization puts numeric columns on comparable scales so the L2 penalty has a comparable effect and the optimizer faces better conditioning. The mean and scale are fitted inside each fold and used unchanged when transforming its validation rows. Tree candidates can use raw numerical order.

## 5. How does a decision tree pick a split?

A tree evaluates thresholds or encoded category indicators and selects the split with the largest weighted decrease in impurity. Gini impurity is 1 − sum of squared class proportions. With a small leaf size, a tree can memorize idiosyncratic training rows.

## 6. Which tree settings reduce overfitting?

Max depth limits the number of decisions along a path and minimum leaf size reduces unstable rules based on rare patterns. In RetainIQ both are search dimensions for the decision tree. Class weighting is a separate choice that changes which mistakes influence splits.

## 7. How does a random forest reduce variance?

It averages many bootstrap trees, each considering a random subset of inputs at each split. Bootstrapping and feature randomness reduce correlation between tree errors. Averaging correlated trees still has a variance floor and does not automatically improve calibration.

## 8. How does gradient boosting differ from bagging?

Gradient boosting adds trees sequentially to improve the ensemble under a differentiable loss. Each new tree follows the loss gradient from predictions of the current ensemble. Bagging fits individual learners on perturbations of the data and averages their predictions.

## 9. What does XGBoost add to gradient boosting?

XGBoost uses first and second derivatives of the objective and adds penalties for tree complexity and leaf weights. Histogram-based splitting groups candidate cut points for efficiency. This project uses CPU hist training and searches bounded tree depth, learning rate, subsampling and positive-class weight.

## 10. How do learning rate and boosting rounds interact?

The learning rate shrinks each new tree contribution. Smaller rates often require more trees to reach the same fit and can improve generalization. Training too many deep trees can still overfit, so compare settings on cross-validation folds under a fixed compute budget.

## 11. What is the dummy baseline?

The default dummy classifier emits the training positive prevalence for every row. Its ROC-AUC is 0.5 under ordinary tie handling and average precision on an evaluation set equals that set's prevalence. It establishes whether the predictors add ranking value.

## 12. Describe bias and variance for this cohort.

A shallow tree may miss genuine interactions, contributing bias. A fully grown tree can adapt to accidental splits, contributing variance. Compare cross-validation variability and training versus validation performance, then investigate broad learning curves before committing to more complexity.

## 13. How would you detect underfitting?

Poor training and validation performance suggests that the available model or inputs cannot explain the observed signal. A dummy comparison gives a floor. Improve measurement quality, inspect residual patterns and consider interactions or higher capacity using training folds.

## 14. How would you diagnose overfitting?

Inspect the gap between in-fold and out-of-fold scores and examine whether gains persist across splits. Strong train scores with weak validation indicate poor generalization. Reduce tree depth, strengthen regularization or collect more representative training data.

## 15. What does regularization do in logistic regression?

The L2 penalty adds a term proportional to the sum of squared coefficients. It reduces sensitivity to correlated predictors and extreme coefficients. Smaller scikit-learn C increases regularization strength, with C chosen by average precision inside CV.

## 16. Why does class imbalance matter here?

Most customers have the No label. Accuracy can be fairly high when the classifier always predicts no churn. Precision, recall and average precision expose whether a limited outreach budget will reach likely churners.

## 17. What is the difference between weight adjustment and oversampling?

Weight adjustment increases the influence of selected training errors on the fitting objective. Oversampling repeats examples or synthesizes new feature vectors. Both can change score calibration, so assess scores against natural-prevalence partitions.

## 18. What is SMOTE, and why was it omitted?

SMOTE creates synthetic minority examples by interpolating between nearest minority neighbors. Applying it after one-hot encoding can create fractional category indicators. This project searches class weighting instead. A justified SMOTENC experiment would run inside each training fold with categorical masks and untouched validation prevalence.

## 19. Why engineer average monthly spending?

Cumulative charges divided by positive tenure approximates a longitudinal spending rate. It can differ from the current monthly charge and can be derived at scoring time given valid fields. A zero tenure or missing cumulative charge produces a missing value that training imputation handles.

## 20. What is the subscribed-services feature?

It counts active phone, multiple lines, internet and internet add-ons from raw service flags. It compresses several binary indicators into a customer engagement measure. Missing service indicators propagate to a missing count instead of being silently counted as No.

## 21. Why preserve explicit No internet service categories?

They describe eligibility and have a different operational meaning from declining an available add-on. The pipeline one-hot encodes both. Check redundancy and correlated attributions because the eligibility information also appears in InternetService.

## 22. How do imputation and categorical encoding handle missing data?

Numeric columns use fold-fitted medians and categories get a dedicated Missing token before one-hot encoding. Generated missing values follow the same treatment. If missingness never occurred in a training category, its unknown token is encoded with all zero indicators in that field's block.

## 23. Why exclude customerID from the model?

The ID is an arbitrary identifier that can let a high-capacity learner memorize individual records. Keep it for deduplication and listings. Make one consistent feature allowlist for both training and prediction.

## 24. What is data leakage?

Leakage occurs when fitting or selecting a model uses information that will be unavailable at prediction time. Examples include fitting an imputer over the final test data and using a billing field updated after cancellation. Prevent both statistical leakage and event-timing leakage.

## 25. How do you isolate preprocessing inside cross-validation?

Wrap feature engineering and ColumnTransformer with the estimator in a scikit-learn Pipeline. RandomizedSearchCV clones and fits it independently in each fold, including the medians and category vocabulary. The selected pipeline is refit on the training partition.

## 26. What does stratification preserve?

It approximately preserves the positive prevalence in each split and fold. This stabilizes imbalanced metrics and avoids accidental class-free folds in suitable sample sizes. A timestamp or group constraint can take priority in longitudinal customer data.

## 27. Why keep a dedicated validation partition after cross-validation?

Cross-validation selects hyperparameters inside the training partition. The separate validation partition ranks the resulting candidates and chooses the policy cutoff. The test set stays untouched while those choices are made, preserving an honest estimate for the locked pipeline.

## 28. How does randomized search spend its budget?

It samples a bounded number of distinct settings from specified finite distributions and evaluates each with the same folds and scoring rule. The seed fixes the sampled settings. A grid becomes expensive when more dimensions are added, and gains outside the sampled region remain unknown.

## 29. How would you choose between random and temporal splitting?

Random stratified splitting provides an IID demonstration when timestamps are absent. Production churn involves forward-looking decisions, so use historical windows with features available at scoring time and later windows for evaluation. Exclude periods where outcome windows would overlap improperly.

## 30. What does ROC-AUC summarize?

It is the probability a randomly selected positive receives a higher score than a negative, with half credit for ties. It is a ranking metric independent of a single cutoff. AUC can obscure low precision when the negative class is large.

## 31. Why select using average precision?

Average precision weights precision by recall increments across thresholds. With a low positive rate, it measures whether the ranked list concentrates churners and has an interpretable prevalence baseline. The comparison uses identical validation rows and reports ROC-AUC alongside it.

## 32. Define precision and recall in outreach terms.

Precision is the fraction of flagged customers who churn in the labeled sample. Recall is the fraction of actual churners that the flag captures. Lowering the cutoff usually grows the queue and increases recall, while precision can vary depending on the score ordering.

## 33. What does F1 score measure?

It is the harmonic mean 2PR/(P+R), so it declines when precision or recall is low. It is cutoff-dependent and emphasizes positives. For an outreach policy, cost and capacity may justify a different operating point than maximum F1.

## 34. What is probability calibration?

Among customers scored near 0.3, roughly 30% should churn if the scores are calibrated for that population. Quantile bins show mean predicted score versus observed rate. A dedicated calibration set or out-of-fold calibration would be needed to fit a calibrator responsibly.

## 35. What is the Brier score?

For binary labels it is the mean squared error between the predicted churn probability and the outcome. Lower is better. It combines calibration and discrimination effects, so inspect a reliability curve and prevalence baseline alongside the score.

## 36. How is the decision cutoff chosen?

Sweep validation cutoffs and minimize $20 per flagged customer plus $100 per missed churner. The threshold and its risk tiers are frozen before test evaluation. Different budgets or treatment effectiveness can justify different utility models and cutoffs.

## 37. How are scenario values computed?

Expected retained customers equal the sum of chosen customers' churn probabilities times the assumed success rate. Estimated net value multiplies that expected count by CLV and subtracts outreach spend. Expected monthly exposure sums probability times monthly charge, excluding missing charges.

## 38. What does SHAP explain in RetainIQ?

Permutation SHAP measures the marginal model effect of adding a raw input to feature coalitions, using background rows from training. The model function maps each perturbed input through the complete fitted pipeline to a churn probability. Attributions are signed probability differences from the baseline.

## 39. Why can explanation importances shift between correlated inputs?

Coalitions sometimes mask one input while keeping a related one. Correlation affects which field receives credit and independent masking can create rare or infeasible customer combinations. Interpret rankings together with domain knowledge and check stability across cohorts.

## 40. How does the fallback differ from SHAP?

The fallback replaces each field once with a typical training value and records the reduction or increase in score. It is useful for directional sensitivity under a concrete reference. Its values need not sum to the prediction difference because interactions are counted under overlapping conditions.

## 41. How do you distinguish data drift, concept drift and performance drift?

Data drift changes P(X); concept drift changes P(Y | X); performance drift changes measured predictive quality. The dashboard checks feature and score distributions. Outcome labels and a defined evaluation window are required to test performance changes.

## 42. How does Jensen–Shannon divergence work here?

It symmetrizes Kullback–Leibler divergence by comparing each distribution to their mean. Using base 2 gives a range from 0 to 1. RetainIQ uses fixed training quantile bins for numeric inputs and discrete category counts, with missingness as its own bin.

## 43. What would MLflow help you reproduce?

Runs store the dataset hash, seed, features, searched winning hyperparameters, runtime and metric values. The selected run links the locally saved artifact and cutoff. Reproduction still requires the exact source code, dependency environment and dataset bytes.

## 44. How do you verify training and serving parity?

Send the same validated input to the API and direct pipeline and compare probabilities within floating-point tolerance. Test single and batch paths, explicit nulls and invalid categories. The same fitted artifact carries preprocessing state into service.

## 45. Why restrict artifact loading?

Joblib deserialization can execute code. The server reads a fixed version format and validates local artifact paths before loading them. Only locally generated bundles in a controlled directory are trusted, and a production service would add artifact signing and restrictive filesystem permissions.

## 46. How would you productionize the API?

Put authenticated ingress and rate limits in front of it. Track service-level health, model schema versions and metrics across replicas. Use staged model publication, rollback, time-based tests and durable aggregated monitoring, then link outcomes for assessment.

## 47. How would you measure retention intervention effectiveness?

Randomize eligible customers between outreach and a control group, with defined follow-up and outcome measurement. Estimate incremental retention and net value with uncertainty, accounting for campaign cost and operational constraints. Churn risk alone does not identify who benefits most from intervention.


## 48. Does XGBoost clearly outperform logistic regression here?

The validation AP difference was +0.000253. Paired stratified validation bootstraps gave an approximate interval of −0.02012 to +0.02199. This comparison uses fixed fitted pipelines and the same resampled rows for both models. The results leave room for either model to lead on a new sample, and logistic regression offers a simpler baseline when operational complexity matters.

## 49. Why is 0.21 the cutoff rather than 0.50?

The validation grid charges $20 for every flag and $100 for every missed churner. The minimum observed cost was at 0.21. That lower cutoff puts more customers into the contact queue and captures more churners. If probabilities were calibrated and this loss described deployment decisions exactly, the expected-loss boundary would be 20/100 = 0.20. The empirical validation choice uses measured scores and outcomes.

## 50. How would you interpret a reliable model with a low or high Brier score?

Brier score averages squared probability errors. At forecast 0.8 with a positive outcome the loss is 0.04, while at forecast 0.2 the loss is 0.64. Reliability asks whether observed frequencies agree with predicted probabilities across score bins. A model can look reliable while offering weak discrimination, so examine the reliability plot, AP and a prevalence-only baseline together.
