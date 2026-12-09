"""Bank Customer Churn - Predictive Risk Scoring Dashboard (Streamlit).

Run locally:   streamlit run app.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
from features import (BASE_NUMERIC, DATA_PATH, MODEL_DIR, RAW_FEATURES,  # noqa: E402
                      add_features, load_data, prepare_xy, pretty_name)

st.set_page_config(page_title="Bank Churn Risk Scoring", page_icon="🏦", layout="wide")

BLUE, RED, AMBER, GREEN = "#2563eb", "#dc2626", "#d97706", "#16a34a"
BANDS = [(0.0, 0.3, "Low", GREEN), (0.3, 0.6, "Medium", AMBER), (0.6, 1.01, "High", RED)]


# ---------------------------------------------------------------- loaders
@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_DIR / "churn_model.joblib")
    model = bundle["pipeline"].named_steps["model"]
    return bundle, shap.TreeExplainer(model)


@st.cache_data
def load_metrics():
    return json.loads((MODEL_DIR / "metrics.json").read_text())


@st.cache_data
def scored_data():
    df = load_data()
    X, y = prepare_xy(df)
    bundle, _ = load_model()
    df = df.copy()
    df["ChurnProbability"] = bundle["pipeline"].predict_proba(X)[:, 1]
    df["RiskBand"] = df["ChurnProbability"].apply(band)
    return df


def band(p):
    for lo, hi, name, _ in BANDS:
        if lo <= p < hi:
            return name
    return "High"


def band_color(p):
    return {b[2]: b[3] for b in BANDS}[band(p)]


def predict(row: dict) -> float:
    bundle, _ = load_model()
    X = pd.DataFrame([row])[RAW_FEATURES]
    X[BASE_NUMERIC] = X[BASE_NUMERIC].astype(float)
    return float(bundle["pipeline"].predict_proba(X)[0, 1])


def explain(row: dict) -> pd.Series:
    """SHAP contribution of each (engineered) feature for one customer, in log-odds."""
    bundle, explainer = load_model()
    pipe = bundle["pipeline"]
    X = pd.DataFrame([row])[RAW_FEATURES]
    X[BASE_NUMERIC] = X[BASE_NUMERIC].astype(float)
    Xt = pipe[:-1].transform(X)
    sv = explainer.shap_values(Xt)
    sv = sv[1] if isinstance(sv, list) else sv
    eng = add_features(X).iloc[0]
    labels = []
    for f in bundle["feature_names"]:
        if f.startswith(("Geography_", "Gender_")):
            col, val = f.split("_", 1)
            shown = "Yes" if eng[col] == val else "No"
        elif f in ("IsActiveMember", "HasCrCard", "ZeroBalance"):
            shown = "Yes" if eng[f] else "No"
        else:
            v = float(eng[f])
            shown = f"{v:,.0f}" if abs(v) >= 100 or v == int(v) else f"{v:.2f}"
        labels.append(f"{pretty_name(f)} = {shown}")
    return pd.Series(np.ravel(sv), index=labels)


def gauge(p: float, title="Churn probability"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 40}},
        title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": band_color(p)},
               "steps": [{"range": [lo * 100, min(hi, 1) * 100], "color": "#f1f5f9"} for lo, hi, *_ in BANDS],
               "threshold": {"line": {"color": "black", "width": 3}, "value": load_model()[0]["threshold"] * 100}},
    ))
    fig.update_layout(height=260, margin=dict(l=35, r=40, t=50, b=10))
    return fig


def customer_form(key: str, defaults: dict | None = None) -> dict:
    d = defaults or {"CreditScore": 650, "Geography": "France", "Gender": "Female", "Age": 42,
                     "Tenure": 5, "Balance": 75000.0, "NumOfProducts": 1, "HasCrCard": 1,
                     "IsActiveMember": 0, "EstimatedSalary": 100000.0}
    c1, c2, c3 = st.columns(3)
    with c1:
        geo = st.selectbox("Geography", ["France", "Germany", "Spain"],
                           index=["France", "Germany", "Spain"].index(d["Geography"]), key=f"{key}_geo")
        gender = st.radio("Gender", ["Female", "Male"], index=["Female", "Male"].index(d["Gender"]),
                          horizontal=True, key=f"{key}_gender")
        age = st.slider("Age", 18, 92, int(d["Age"]), key=f"{key}_age")
        credit = st.slider("Credit score", 350, 850, int(d["CreditScore"]), key=f"{key}_cs")
    with c2:
        tenure = st.slider("Tenure (years with bank)", 0, 10, int(d["Tenure"]), key=f"{key}_ten")
        balance = st.number_input("Account balance (€)", 0.0, 260000.0, float(d["Balance"]), 1000.0,
                                  key=f"{key}_bal")
        salary = st.number_input("Estimated salary (€)", 0.0, 200000.0, float(d["EstimatedSalary"]), 1000.0,
                                 key=f"{key}_sal")
    with c3:
        products = st.select_slider("Number of products", [1, 2, 3, 4], int(d["NumOfProducts"]),
                                    key=f"{key}_prod")
        card = st.toggle("Has credit card", bool(d["HasCrCard"]), key=f"{key}_card")
        active = st.toggle("Active member", bool(d["IsActiveMember"]), key=f"{key}_act")
    return {"CreditScore": credit, "Geography": geo, "Gender": gender, "Age": age, "Tenure": tenure,
            "Balance": balance, "NumOfProducts": products, "HasCrCard": int(card),
            "IsActiveMember": int(active), "EstimatedSalary": salary}


# ---------------------------------------------------------------- pages
def page_overview():
    st.title("🏦 Bank Customer Churn — Predictive Risk Scoring")
    st.caption("European Bank dataset · 10,000 retail customers · XGBoost churn model with SHAP explanations")
    df, m = scored_data(), load_metrics()
    best = m["results"][m["best_model"]]["test"]
    c = st.columns(5)
    c[0].metric("Customers", f"{len(df):,}")
    c[1].metric("Actual churn rate", f"{df['Exited'].mean():.1%}")
    c[2].metric("High-risk customers", f"{(df['RiskBand'] == 'High').sum():,}")
    c[3].metric("Model ROC-AUC (test)", f"{best['roc_auc']:.3f}")
    c[4].metric("Recall (test)", f"{best['recall']:.1%}")

    st.subheader("Where churn concentrates")
    col1, col2 = st.columns(2)
    for col, feat, title in [(col1, "Geography", "Churn rate by country"),
                             (col2, "NumOfProducts", "Churn rate by number of products")]:
        r = df.groupby(feat)["Exited"].mean().mul(100).reset_index()
        r[feat] = r[feat].astype(str)
        fig = px.bar(r, x=feat, y="Exited", text_auto=".1f", title=title, color_discrete_sequence=[BLUE])
        fig.update_layout(yaxis_title="Churn rate (%)", height=330)
        col.plotly_chart(fig, width="stretch")
    col3, col4 = st.columns(2)
    d = df.assign(AgeBand=pd.cut(df["Age"], [17, 30, 40, 50, 60, 100],
                                 labels=["18-30", "31-40", "41-50", "51-60", "60+"]))
    r = d.groupby("AgeBand", observed=True)["Exited"].mean().mul(100).reset_index()
    fig = px.bar(r, x="AgeBand", y="Exited", text_auto=".1f", title="Churn rate by age band",
                 color_discrete_sequence=[BLUE])
    fig.update_layout(yaxis_title="Churn rate (%)", height=330)
    col3.plotly_chart(fig, width="stretch")
    r = df.assign(Active=df["IsActiveMember"].map({1: "Active", 0: "Inactive"})) \
          .groupby(["Geography", "Active"])["Exited"].mean().mul(100).reset_index()
    fig = px.bar(r, x="Geography", y="Exited", color="Active", barmode="group", text_auto=".1f",
                 title="Churn rate: country x activity", color_discrete_sequence=[BLUE, RED])
    fig.update_layout(yaxis_title="Churn rate (%)", height=330)
    col4.plotly_chart(fig, width="stretch")


def page_calculator():
    st.title("🧮 Customer Churn Risk Calculator")
    st.write("Enter a customer's profile to get a churn probability, a risk band and the reasons behind it.")
    row = customer_form("calc")
    p = predict(row)
    thr = load_model()[0]["threshold"]
    st.divider()
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.plotly_chart(gauge(p), width="stretch")
        flag = "⚠️ Likely to churn" if p >= thr else "✅ Likely to stay"
        st.markdown(f"**Risk band:** :{ {'Low': 'green', 'Medium': 'orange', 'High': 'red'}[band(p)] }"
                    f"[{band(p)}]  \n**Churn flag (threshold {thr:.2f}):** {flag}")
    with c2:
        contrib = explain(row)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
        fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                               marker_color=[RED if v > 0 else GREEN for v in top.values]))
        fig.update_layout(title="Why? Top drivers for this customer (SHAP)",
                          xaxis_title="← lowers risk · raises risk →", height=330,
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")


def page_whatif():
    st.title("🔁 What-If Scenario Simulator")
    st.write("Start from a customer, change engagement and product levers, and see how churn risk moves.")
    with st.expander("1 · Baseline customer", expanded=True):
        base = customer_form("base", {"CreditScore": 620, "Geography": "Germany", "Gender": "Female",
                                      "Age": 48, "Tenure": 3, "Balance": 110000.0, "NumOfProducts": 1,
                                      "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 90000.0})
    st.subheader("2 · Retention levers")
    c = st.columns(4)
    scen = dict(base)
    k = abs(hash(tuple(sorted(base.items()))))  # reset levers whenever the baseline changes
    scen["IsActiveMember"] = int(c[0].toggle("Make active member", bool(base["IsActiveMember"]), key=f"w_act_{k}"))
    scen["NumOfProducts"] = c[1].select_slider("Products held", [1, 2, 3, 4], base["NumOfProducts"], key=f"w_prod_{k}")
    scen["HasCrCard"] = int(c[2].toggle("Has credit card", bool(base["HasCrCard"]), key=f"w_card_{k}"))
    scen["Balance"] = c[3].slider("Balance (€)", 0, 260000, int(base["Balance"]), 5000, key=f"w_bal_{k}")
    scen["Tenure"] = st.slider("Tenure after intervention (years)", 0, 10, base["Tenure"], key=f"w_ten_{k}")

    p0, p1 = predict(base), predict(scen)
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(gauge(p0, "Baseline"), width="stretch")
    c2.plotly_chart(gauge(p1, "Scenario"), width="stretch")
    with c3:
        st.metric("Change in churn probability", f"{p1:.1%}", f"{(p1 - p0) * 100:+.1f} pts", delta_color="inverse")
        st.caption(f"Baseline band: **{band(p0)}** → Scenario band: **{band(p1)}**")

    st.subheader("3 · Sensitivity curves for this customer")
    s1, s2 = st.columns(2)
    prods = pd.DataFrame({"Products": [1, 2, 3, 4],
                          "Inactive": [predict({**scen, "NumOfProducts": k, "IsActiveMember": 0}) for k in range(1, 5)],
                          "Active": [predict({**scen, "NumOfProducts": k, "IsActiveMember": 1}) for k in range(1, 5)]})
    fig = px.line(prods.melt("Products", var_name="Status", value_name="p"), x="Products", y="p",
                  color="Status", markers=True, title="Churn probability vs products held",
                  color_discrete_sequence=[RED, BLUE])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Churn probability", height=330)
    s1.plotly_chart(fig, width="stretch")
    ages = list(range(20, 81, 2))
    fig = px.line(x=ages, y=[predict({**scen, "Age": a}) for a in ages], title="Churn probability vs age",
                  color_discrete_sequence=[BLUE])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Churn probability", xaxis_title="Age", height=330)
    s2.plotly_chart(fig, width="stretch")


def page_distribution():
    st.title("📊 Churn Probability Distribution")
    df = scored_data()
    geo = st.multiselect("Filter by country", ["France", "Germany", "Spain"], ["France", "Germany", "Spain"])
    d = df[df["Geography"].isin(geo)]
    if d.empty:
        st.info("Select at least one country.")
        return
    c = st.columns(3)
    for col, (_, _, name, _) in zip(c, BANDS):
        seg = d[d["RiskBand"] == name]
        col.metric(f"{name} risk customers", f"{len(seg):,}")
        col.caption(f"Actual churn in this band: **{seg['Exited'].mean():.0%}**" if len(seg) else "—")
    fig = px.histogram(d.assign(Actual=d["Exited"].map({0: "Retained", 1: "Churned"})),
                       x="ChurnProbability", color="Actual", nbins=50, barmode="overlay", opacity=.65,
                       color_discrete_map={"Retained": BLUE, "Churned": RED},
                       title="Predicted churn probability, split by what actually happened")
    fig.add_vline(load_model()[0]["threshold"], line_dash="dash", annotation_text="decision threshold")
    fig.update_layout(height=380, xaxis_title="Predicted churn probability")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Highest-risk customers still with the bank")
    n = st.slider("How many?", 10, 200, 25, 5)
    top = d[d["Exited"] == 0].nlargest(n, "ChurnProbability")[
        ["CustomerId", "Surname", "Geography", "Gender", "Age", "Tenure", "Balance", "NumOfProducts",
         "IsActiveMember", "ChurnProbability", "RiskBand"]]
    st.dataframe(top.style.format({"ChurnProbability": "{:.1%}", "Balance": "€{:,.0f}"}),
                 width="stretch", hide_index=True)
    st.download_button("Download as CSV", top.to_csv(index=False), "high_risk_customers.csv", "text/csv")


def page_importance():
    st.title("🔍 Feature Importance & Model Performance")
    m = load_metrics()
    shap_imp = pd.Series(m["top_features_shap"]).sort_values()
    fig = px.bar(x=shap_imp.values, y=shap_imp.index, orientation="h", color_discrete_sequence=[BLUE],
                 title="Global drivers of churn — mean |SHAP value| (test set)")
    fig.update_layout(height=420, xaxis_title="Mean |SHAP| (log-odds)", yaxis_title="")
    st.plotly_chart(fig, width="stretch")

    figs = ROOT / "reports" / "figures"
    c1, c2 = st.columns(2)
    c1.image(str(figs / "10_shap_summary.png"), caption="SHAP summary: red = high feature value")
    c2.image(str(figs / "06_roc_curves.png"), caption="ROC curves for all models")
    st.image(str(figs / "11_partial_dependence.png"), caption="Partial dependence plots")

    st.subheader("Model comparison (test set, threshold tuned on cross-validation)")
    rows = []
    for name, r in m["results"].items():
        t = r["test"]
        rows.append({"Model": name, "CV ROC-AUC": r["cv_roc_auc"], "Threshold": r["threshold"],
                     "Accuracy": t["accuracy"], "Precision": t["precision"], "Recall": t["recall"],
                     "F1": t["f1"], "ROC-AUC": t["roc_auc"]})
    tbl = pd.DataFrame(rows).set_index("Model")
    st.dataframe(tbl.style.format("{:.3f}").highlight_max(axis=0, color="#dbeafe"), width="stretch")
    st.caption(f"Selected model: **{m['best_model']}** (highest cross-validated ROC-AUC).")


def page_batch():
    st.title("📁 Batch Scoring")
    st.write("Upload a CSV with the same columns as the training data to score many customers at once.")
    st.code(", ".join(RAW_FEATURES), language=None)
    file = st.file_uploader("CSV file", type="csv")
    if file is None:
        st.caption(f"No file? Try the bundled dataset: `{DATA_PATH.relative_to(ROOT)}`")
        return
    df = pd.read_csv(file)
    missing = [c for c in RAW_FEATURES if c not in df]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        return
    X = df[RAW_FEATURES].copy()
    X[BASE_NUMERIC] = X[BASE_NUMERIC].astype(float)
    bundle, _ = load_model()
    df["ChurnProbability"] = bundle["pipeline"].predict_proba(X)[:, 1]
    df["RiskBand"] = df["ChurnProbability"].apply(band)
    df["ChurnFlag"] = (df["ChurnProbability"] >= bundle["threshold"]).astype(int)
    st.success(f"Scored {len(df):,} customers — {(df['RiskBand'] == 'High').sum():,} high risk.")
    st.dataframe(df.head(200), width="stretch", hide_index=True)
    st.download_button("Download scored CSV", df.to_csv(index=False), "scored_customers.csv", "text/csv")


PAGES = {
    "Overview": page_overview,
    "Risk Calculator": page_calculator,
    "What-If Simulator": page_whatif,
    "Probability Distribution": page_distribution,
    "Feature Importance": page_importance,
    "Batch Scoring": page_batch,
}

with st.sidebar:
    st.header("Navigation")
    choice = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Risk bands: **Low** < 30% · **Medium** 30–60% · **High** ≥ 60%")
    st.caption("Predictive Modeling & Risk Scoring for Bank Customer Churn · Unified Mentor project")

PAGES[choice]()
