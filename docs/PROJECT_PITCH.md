# RetainIQ ML two-minute technical pitch

I built RetainIQ ML as a churn scoring system using IBM's sample of 7,043 fictional telco customers. The engineering goal was reproducible model evaluation and serving. The analytical goal was to rank customers for review under explicit outreach costs.

I validate the raw CSV and its checksum, exclude the ID and churn label from model inputs, and engineer features such as spending per tenure month. I use a stratified 60/20/20 split. Median imputation, categorical encoding, and optional scaling live inside each scikit-learn pipeline, so each cross-validation fold learns its own preprocessing. I compared a dummy baseline, logistic regression, a tree, a random forest, gradient boosting, and XGBoost.

XGBoost had the highest observed validation average precision, but the differences among the leading models were small. I kept it as the reproducible benchmark and used paired validation bootstrap intervals to communicate the uncertainty. I selected a 0.21 cutoff on validation by minimizing a stated cost for contacts and missed churners. On the held-out 1,409 customers, XGBoost scored 0.844 ROC-AUC, 0.665 average precision, and 83.2% recall at that cutoff.

I saved the versioned model pipeline and tracked the experiments in MLflow. FastAPI uses that same artifact for individual and batch predictions, and Streamlit provides an analyst interface. Permutation SHAP shows how inputs affect individual scores. A local monitor checks numeric, categorical, and missingness shifts, and a controlled simulation verifies its behavior. Those outputs support model review. Customer intervention effects and actual savings would require outcome tracking and an experiment.

[Technical evidence](FINAL_RELEASE_REPORT.md) · [Code map](CODE_MAP.md)
