import numpy as np


def actions(customer, risk):
    if risk == "Low":
        return ["Continue routine service and monitor future changes."]
    recommendations = []
    if customer["Contract"] == "Month-to-month":
        recommendations.append("Discuss term-plan options and disclose any commitment or fees.")
    if customer["TechSupport"] == "No" and customer["InternetService"] in ("DSL", "Fiber optic"):
        recommendations.append("Offer a support check-in and review unresolved service issues.")
    if customer["tenure"] is not None and customer["tenure"] <= 12:
        recommendations.append("Offer an onboarding check-in and confirm the plan meets current needs.")
    return recommendations or ["Review recent support history and ask about service satisfaction."]


def scenario(probabilities, monthly_charges, contact_cost, lifetime_value, success_rate):
    scores = np.asarray(probabilities)
    charges = np.asarray(monthly_charges, dtype=float)
    saved = scores.sum() * success_rate
    spend = len(scores) * contact_cost
    return {"monthly_revenue_exposure": float(np.nansum(scores * charges)),
            "missing_monthly_charges": int(np.isnan(charges).sum()),
            "expected_retained": float(saved), "outreach_cost": float(spend),
            "estimated_net_value": float(saved * lifetime_value - spend)}
