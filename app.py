import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.business_analytics import scenario
from src.config import API_URL, CATEGORIES, DATA, FEATURES, MAX_BATCH, NUMERIC, REPORTS
from src.data_loader import load_data
from src.predict import read_json, validate_batch


COLORS = ["#3b82f6", "#f59e0b", "#f43f5e"]


def request(route, payload=None):
    with httpx.Client(base_url=API_URL, timeout=60) as client:
        response = client.get(route) if payload is None else client.post(route, json=payload)
        if response.is_error:
            raise ValueError(response.json().get("detail", response.reason_phrase))
        return response.json()


def chart(figure):
    figure.update_layout(margin=dict(l=12, r=12, t=40, b=16))
    st.plotly_chart(figure, use_container_width=True)


@st.cache_data
def cohort(data_mtime, report_mtime):
    return load_data(DATA)[0], read_json(REPORTS / "eda.json")


@st.cache_data
def sample_scores(dataset_hash, version, frame):
    rows = frame[FEATURES].astype(object).where(frame[FEATURES].notna(), None).to_dict("records")
    results = []
    for offset in range(0, len(rows), MAX_BATCH):
        results.extend(request("/predict-batch", {"customers": rows[offset:offset + MAX_BATCH]}))
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(results)], axis=1)


def overview(info):
    if not DATA.is_file() or not (REPORTS / "eda.json").is_file():
        st.info("Run the IBM download and EDA commands to make the cohort available.")
        return
    frame, eda = cohort(DATA.stat().st_mtime_ns, (REPORTS / "eda.json").stat().st_mtime_ns)
    count, churn, monthly = st.columns(3)
    count.metric("Customers", f"{len(frame):,}")
    churn.metric("Observed churn rate", f"{eda['churn_rate']:.1%}")
    monthly.metric("Average monthly charge", f"${frame.MonthlyCharges.mean():,.2f}")
    st.caption("IBM demonstration cohort · observed churn labels")
    left, right = st.columns(2)
    with left:
        counts = pd.Series(eda["churn_counts"], name="Customers").rename_axis("Churn").reset_index()
        chart(px.bar(counts, x="Churn", y="Customers", title="Observed churn"))
    with right:
        segment = st.selectbox("Compare churn by", list(eda["segments"]))
        chart(px.bar(pd.DataFrame(eda["segments"][segment]), x=segment, y="churn_rate",
                     hover_data=["size"], title="Observed churn by segment").update_yaxes(tickformat=".0%"))
    if info and st.toggle("Score the IBM cohort"):
        st.caption("This local demonstration includes training customers. Scores are for workflow exploration.")
        scored = sample_scores(info["dataset_sha256"], info["version"], frame)
        chart(px.bar(scored.risk_category.value_counts().rename_axis("Risk").reset_index(name="Customers"),
                     x="Risk", y="Customers", color="Risk",
                     color_discrete_map=dict(zip(["Low", "Medium", "High"], COLORS))))
        high = scored.query("risk_category == 'High'").sort_values("churn_probability", ascending=False)
        st.subheader("High-risk customers")
        st.dataframe(high[["customerID", "Contract", "tenure", "MonthlyCharges", "churn_probability"]].head(30),
                     hide_index=True, use_container_width=True)
        assumptions(high)


def assumptions(high):
    st.subheader("Retention scenario")
    st.caption("Scenario estimates based on model scores and adjustable assumptions.")
    left, center, right = st.columns(3)
    cost = left.number_input("Cost per outreach", min_value=0., value=20., step=5.)
    value = center.number_input("Customer lifetime value", min_value=0., value=250., step=25.)
    success = right.slider("Assumed intervention success", 0., 1., .2, .01)
    result = scenario(high.churn_probability, high.MonthlyCharges, cost, value, success)
    exposure, retained, net = st.columns(3)
    exposure.metric("Monthly revenue exposure", f"${result['monthly_revenue_exposure']:,.0f}")
    retained.metric("Expected retained customers", f"{result['expected_retained']:.1f}")
    net.metric("Estimated net value", f"${result['estimated_net_value']:,.0f}")
    st.caption(f"Scenario outreach cost ${result['outreach_cost']:,.0f}. "
               f"Revenue exposure excludes {result['missing_monthly_charges']} missing charges.")


def explanation(result):
    factors = pd.DataFrame(result["contributions"]).head(10)
    factors["Direction"] = factors.contribution.map(lambda value: "Raises score" if value > 0 else "Lowers score")
    chart(px.bar(factors, x="contribution", y="feature", color="Direction", orientation="h",
                 color_discrete_map={"Raises score": COLORS[2], "Lowers score": COLORS[0]})
          .update_yaxes(autorange="reversed"))
    st.caption(f"{result['method']} · baseline probability {result['baseline_probability']:.1%}. "
               "Contributions describe the model's predictions.")


def individual():
    with st.form("customer"):
        columns = st.columns(3)
        row = {}
        for index, (name, value) in enumerate(zip(NUMERIC, [12, 70., 840.])):
            row[name] = columns[index].number_input(name, min_value=0 if name == "tenure" else 0., value=value)
        columns = st.columns(3)
        for index, (name, categories) in enumerate(CATEGORIES.items()):
            row[name] = columns[index % 3].selectbox(name, (*categories, None),
                                                     format_func=lambda item: "Missing" if item is None else str(item))
        if st.form_submit_button("Assess churn risk", type="primary"):
            st.session_state.individual = request("/explain", row)
    result = st.session_state.get("individual")
    if result:
        left, middle, right = st.columns(3)
        left.metric("Churn probability", f"{result['churn_probability']:.1%}")
        middle.metric("Risk tier", result["risk_category"])
        right.metric("Scoring latency", f"{result['prediction_latency_ms']:.1f} ms")
        explanation(result)
        st.subheader("Suggested outreach")
        for action in result["retention_actions"]:
            st.write(f"- {action}")


def batch():
    st.caption(f"CSV must include all {len(FEATURES)} model fields. Maximum {MAX_BATCH:,} customers.")
    if DATA.is_file():
        example = load_data(DATA)[0][["customerID", *FEATURES]].head(5)
        st.download_button("Download sample CSV", example.to_csv(index=False), "retainiq-example.csv", "text/csv")
    uploaded = st.file_uploader("Customer CSV", type="csv")
    if uploaded is None:
        return
    frame = pd.read_csv(uploaded, nrows=MAX_BATCH + 1)
    key = (uploaded.file_id, uploaded.size)
    if st.button("Score customers", type="primary"):
        payload = [row.model_dump() for row in validate_batch(frame)]
        scores = pd.DataFrame(request("/predict-batch", {"customers": payload}))
        combined = pd.concat([frame.drop(columns=list(scores.columns), errors="ignore"), scores], axis=1)
        st.session_state.batch_result = (key, combined)
    previous = st.session_state.get("batch_result")
    if previous and previous[0] == key:
        result = previous[1]
        high = result.query("risk_category == 'High'").sort_values("churn_probability", ascending=False)
        st.metric("High-risk customers", f"{len(high):,}")
        st.dataframe(high if st.toggle("High risk only", value=True) else result, hide_index=True)
        st.download_button("Export scored CSV", result.to_csv(index=False), "retainiq-scored.csv", "text/csv")


def performance(info):
    report = request("/metrics")
    st.subheader(f"Selected model · {info['model']}")
    left, middle, right = st.columns(3)
    left.metric("Test ROC-AUC", f"{report['test']['roc_auc']:.3f}")
    middle.metric("Test average precision", f"{report['test']['average_precision']:.3f}")
    right.metric("Decision threshold", f"{info['threshold']:.2f}")
    table = pd.DataFrame(report["validation"])
    chart(px.bar(table.sort_values("average_precision"), x="average_precision", y="model",
                 range_x=[0, 1], title="Model comparison · validation average precision"))
    st.dataframe(table.drop(columns=["parameters", "confusion_matrix"]), hide_index=True)
    chart_type = st.radio("Curve", ["roc", "pr", "calibration"], horizontal=True)
    x, y = {"roc": ("fpr", "tpr"), "pr": ("recall", "precision"),
            "calibration": ("predicted", "observed")}[chart_type]
    figure = go.Figure()
    for name, curves in {**report["validation_curves"], f"{info['model']} · test": report["test_curves"]}.items():
        figure.add_scatter(x=curves[chart_type][x], y=curves[chart_type][y], mode="lines", name=name)
    figure.update_layout(xaxis_title=x, yaxis_title=y)
    chart(figure)
    model = st.selectbox("Confusion matrix", ["Selected model · test", *table.model])
    values = report["test"] if model.endswith("· test") else next(row for row in report["validation"] if row["model"] == model)
    chart(px.imshow(values["confusion_matrix"], x=["No churn", "Churn"], y=["No churn", "Churn"],
                    labels={"x": "Predicted", "y": "Observed", "color": "Customers"}, text_auto=True))


def global_explanations():
    data = request("/metrics")["explainability"]
    st.caption(f"{data['method']} on a sample of validation customers.")
    global_table = pd.Series(data["global"]).rename_axis("Feature").reset_index(name="Mean absolute contribution")
    chart(px.bar(global_table.head(12), x="Mean absolute contribution", y="Feature").update_yaxes(autorange="reversed"))
    top = global_table.Feature.head(10).tolist()
    summary = pd.DataFrame(data["summary"]).query("feature in @top")
    chart(px.strip(summary, x="contribution", y="feature", hover_data=["value"],
                   category_orders={"feature": top}, title="Signed contributions across customers"))
    examples = data["highest_scoring_validation_examples"]
    selected = st.selectbox("High-risk validation example", range(len(examples)),
                            format_func=lambda i: f"Customer {i+1} · {examples[i]['probability']:.1%}")
    example = examples[selected]
    explanation({"method": data["method"], "baseline_probability": example["baseline"],
                 "contributions": [{"feature": field, "contribution": value} for field, value in
                                   sorted(example["contributions"].items(), key=lambda item: -abs(item[1]))]})


def monitoring():
    stats = request("/monitoring")
    st.caption(stats["scope"] + " · includes dashboard and API demo requests")
    left, middle, right = st.columns(3)
    left.metric("Scored customers", stats["prediction_count"])
    middle.metric("Customers in drift window", stats["window_count"])
    latency = stats["p95_scoring_ms_per_customer"]
    right.metric("P95 scoring time / customer", "—" if latency is None else f"{latency:.1f} ms")
    if stats["score_distribution"]:
        bins = pd.Series(stats["score_distribution"]).sort_index().rename_axis("Training quantile bin").reset_index(name="Count")
        chart(px.bar(bins, x="Training quantile bin", y="Count", title="Recent prediction scores"))
    if stats["features"]:
        st.caption(f"Alert threshold for Jensen–Shannon divergence or absolute missing-rate change · {stats['drift_threshold']:.2f}")
        st.dataframe(pd.DataFrame(stats["features"]).sort_values("js_divergence", ascending=False), hide_index=True)
    else:
        st.info(f"Drift checks start after {stats['minimum_window']} scored customers.")
    st.button("Refresh")


st.set_page_config(page_title="RetainIQ ML", page_icon="📊", layout="wide")
st.title("RetainIQ ML")
page = st.sidebar.radio("Workspace", ["Overview", "Individual prediction", "Batch prediction",
                                      "Model performance", "Explainability", "Monitoring"])
try:
    model_info = request("/model-info")
except (httpx.HTTPError, ValueError):
    model_info = None
st.sidebar.caption(f"{model_info['model']} · local model" if model_info else "Model API unavailable")
st.header(page)
try:
    if page == "Overview":
        overview(model_info)
    elif not model_info:
        st.info("Start the local FastAPI service with a trained model to use this section.")
    elif page == "Model performance":
        performance(model_info)
    else:
        {"Individual prediction": individual, "Batch prediction": batch,
         "Explainability": global_explanations, "Monitoring": monitoring}[page]()
except (httpx.HTTPError, ValueError) as error:
    st.error(str(error))

