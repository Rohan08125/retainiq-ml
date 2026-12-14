import argparse
import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CATEGORIES, DATA, FIXTURE, NUMERIC, REPORTS
from src.data_loader import parse_csv, validate
from src.feature_engineering import engineer
from src.plots import save



def run(path=DATA, output=REPORTS):
    raw = parse_csv(path)
    data = validate(raw)
    cohort = data.assign(churn=data.Churn.eq("Yes").astype(int),
                         tenure_group=engineer(data).tenure_group)
    segments = {}
    for field in ["Contract", "PaymentMethod", "tenure_group", "InternetService"]:
        table = cohort.groupby(field, dropna=False).churn.agg(["size", "mean"]).reset_index()
        segments[field] = table.rename(columns={"mean": "churn_rate"}).to_dict("records")
    numeric_corr = cohort[[*NUMERIC, "churn"]].corr()
    profile = {"raw_dimensions": list(raw.shape), "clean_dimensions": list(data.shape),
               "raw_dtypes": raw.dtypes.astype(str).to_dict(),
               "clean_dtypes": data.dtypes.astype(str).to_dict(),
               "exact_duplicates": int(raw.duplicated().sum()),
               "duplicate_identifiers": int(raw.customerID.duplicated().sum()),
               "missing": data.isna().sum().to_dict(), "churn_counts": data.Churn.value_counts().to_dict(),
               "churn_rate": float(cohort.churn.mean()), "segments": segments}
    output.mkdir(parents=True, exist_ok=True)
    (output / "eda.json").write_text(json.dumps(profile, indent=2, allow_nan=False), encoding="utf-8")
    figures = output / "figures"
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for field, ax in zip(NUMERIC, axes):
        sns.histplot(cohort, x=field, hue="Churn", element="step", stat="density",
                     common_norm=False, bins=25, ax=ax)
    sns.countplot(cohort, x="Churn", ax=axes[3])
    save(fig, figures / "eda-numerical.png")

    fig, axes = plt.subplots(4, 4, figsize=(17, 13))
    for field, ax in zip(CATEGORIES, axes.flat):
        sns.countplot(cohort, y=field, hue="Churn", legend=field == "gender", ax=ax)
        ax.set(ylabel=None, title=field, xlabel=None)
    save(fig, figures / "eda-categorical.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for (field, values), ax in zip(segments.items(), axes.flat):
        plot_data = pd.DataFrame(values)
        plot_data[field] = plot_data.apply(lambda row: f"{row[field]} (n={row['size']})", axis=1)
        sns.barplot(plot_data, x="churn_rate", y=field, ax=ax)
        ax.set(xlim=(0, 1), ylabel=None, title=field)
    save(fig, figures / "eda-segments.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(numeric_corr, annot=True, fmt=".2f", center=0, vmin=-1, vmax=1, cmap="vlag", ax=ax)
    save(fig, figures / "eda-correlation.png")
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    print(run(FIXTURE, REPORTS / "fixture") if args.synthetic else run())

