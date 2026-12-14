import numpy as np
import pandas as pd

from src.config import FEATURES, SEED


def shap_values(model, background, customers):
    import shap

    def score(matrix):
        return model.predict_proba(pd.DataFrame(matrix, columns=FEATURES))[:, 1]

    # Evaluation budget is twice the input width plus one per permutation.
    groups = {field: {value: index for index, value in enumerate(
        pd.concat([background[field], customers[field]]).dropna().unique())}
        for field in FEATURES}

    def encode(frame):
        return np.column_stack([frame[field].map(groups[field]).fillna(-1) for field in FEATURES])

    inverse = {field: {index: value for value, index in options.items()} for field, options in groups.items()}

    def decode_score(matrix):
        decoded = {field: pd.Series(matrix[:, index]).map(inverse[field])
                   for index, field in enumerate(FEATURES)}
        return score(decoded)

    masker = shap.maskers.Independent(encode(background), max_samples=len(background))
    explainer = shap.PermutationExplainer(decode_score, masker, feature_names=FEATURES, seed=SEED)
    result = explainer(encode(customers), max_evals=3 * (2 * len(FEATURES) + 1), silent=True)
    return result.values, result.base_values, "Permutation SHAP"


def contributions(model, background, customers):
    try:
        return shap_values(model, background, customers)
    except (ImportError, TypeError, ValueError, AttributeError, RuntimeError):
        # Per-feature probability difference from replacing it with a training reference.
        baseline_row = background.mode(dropna=True).iloc[0]
        prediction = model.predict_proba(customers)[:, 1]
        values = []
        for field in FEATURES:
            perturbed = customers.assign(**{field: baseline_row[field]})
            values.append(prediction - model.predict_proba(perturbed)[:, 1])
        reference = pd.DataFrame([baseline_row], columns=FEATURES)
        base = model.predict_proba(reference)[:, 1]
        return np.column_stack(values), np.repeat(base, len(customers)), "One-feature reference sensitivity"
