import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

st.set_page_config(page_title="AI Customer Churn & Decision Support", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_excel("Project Dataset.xlsx", sheet_name="Customer Intelligence Data")
    df["Churned_Flag"] = (df["Churned"] == "Yes").astype(int)
    df["Tickets_Per_Tenure"] = df["Support_Tickets_90D"] / (df["Tenure_Months"] + 1)
    df["Spend_Per_Txn"] = df["Monthly_Spend_INR"] / (df["Transactions_90D"] + 1)
    df["Age_Group"] = pd.cut(df["Age"], bins=[18, 30, 45, 65], labels=["20-30", "31-45", "46-65"])
    return df

df = load_data()

@st.cache_resource
def train_models(data):
    features = [
        "Age", "Region", "Tenure_Months", "Plan_Type", "Monthly_Spend_INR",
        "Transactions_90D", "App_Sessions_30D", "Days_Since_Last_Activity",
        "Support_Tickets_90D", "Avg_Resolution_Hours", "Payment_Failures_90D",
        "Satisfaction_Score", "Discount_Usage_Pct", "AutoPay_Enabled", "Contract_Type",
        "Tickets_Per_Tenure", "Spend_Per_Txn"
    ]
    cat_cols = ["Region", "Plan_Type", "AutoPay_Enabled", "Contract_Type"]
    num_cols = [c for c in features if c not in cat_cols]

    X = data[features]
    y = data["Churned_Flag"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    prev_score_test = data.loc[X_test.index, "Previous_Churn_Risk_Score"]

    prep_scaled = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols)
    ])
    prep_tree = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols)
    ])

    lr_model = Pipeline([
        ("prep", prep_scaled),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    ])
    rf_model = Pipeline([
        ("prep", prep_tree),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42))
    ])

    lr_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    lr_probs = lr_model.predict_proba(X_test)[:, 1]
    rf_probs = rf_model.predict_proba(X_test)[:, 1]

    ohe_names = lr_model.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols)
    all_names = list(ohe_names) + num_cols
    coef_df = pd.DataFrame({
        "Feature": all_names,
        "Impact": lr_model.named_steps["clf"].coef_[0]
    })
    coef_df["Abs"] = coef_df["Impact"].abs()
    top_drivers = coef_df.sort_values("Abs", ascending=False).head(10).sort_values("Impact")

    return lr_model, rf_model, X_test, y_test, lr_probs, rf_probs, prev_score_test, top_drivers

lr_model, rf_model, X_test, y_test, lr_probs, rf_probs, prev_score_test, top_drivers = train_models(df)

# Sidebar Controls
st.sidebar.header("Decision Support Controls")
model_choice = st.sidebar.selectbox("Active Prediction Model", ["Logistic Regression (Champion)", "Random Forest (Tuned)"])
risk_threshold = st.sidebar.slider("High-Risk Threshold (%)", 20, 80, 65) / 100.0
selected_regions = st.sidebar.multiselect("Filter Dashboard by Region", df["Region"].unique(), default=list(df["Region"].unique()))
filtered_df = df[df["Region"].isin(selected_regions)]

active_model = lr_model if "Logistic" in model_choice else rf_model
active_probs = lr_probs if "Logistic" in model_choice else rf_probs

st.title("AI-Powered Customer Churn Prediction & Decision Support Platform")
st.caption("MCA AI & ML Project (MCA-AIML-PROJECT-001) | End-to-End Analytics, Explainability & Responsible AI")

tab1, tab2, tab3 = st.tabs(["1. Executive KPI Dashboard", "2. Live Customer Simulator & Recommendations", "3. Model Performance & Responsible AI"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    churn_rate = filtered_df["Churned_Flag"].mean() * 100
    arpu = filtered_df["Monthly_Spend_INR"].mean()
    mrr_lost = filtered_df[filtered_df["Churned_Flag"] == 1]["Monthly_Spend_INR"].sum()

    c1.metric("Total Customers", f"{len(filtered_df):,}")
    c2.metric("Churn Rate", f"{churn_rate:.2f}%")
    c3.metric("Monthly ARPU", f"₹{arpu:,.2f}")
    c4.metric("Monthly Revenue Lost", f"₹{mrr_lost:,.0f}")

    col1, col2 = st.columns(2)
    with col1:
        fig1 = px.bar(
            filtered_df.groupby("Contract_Type")["Churned_Flag"].mean().reset_index(),
            x="Contract_Type", y="Churned_Flag", title="Churn Rate by Contract Type",
            labels={"Churned_Flag": "Churn Rate"}
        )
        fig1.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        fig2 = px.bar(
            filtered_df.groupby("AutoPay_Enabled")["Churned_Flag"].mean().reset_index(),
            x="AutoPay_Enabled", y="Churned_Flag", title="Churn Rate by AutoPay Status",
            labels={"Churned_Flag": "Churn Rate"}
        )
        fig2.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.bar(
        top_drivers, x="Impact", y="Feature", orientation="h",
        color=top_drivers["Impact"] > 0,
        color_discrete_map={True: "#d9534f", False: "#5cb85c"},
        title="Top 10 Global Churn Drivers (Red = Increases Risk, Green = Reduces Risk)"
    )
    fig3.update_layout(showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)

with tab2:
    st.subheader("Predict Individual Customer Churn & Generate Retention Playbook")
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", 18, 80, 35)
        region = st.selectbox("Region", df["Region"].unique())
        tenure = st.slider("Tenure (Months)", 1, 72, 12)
        plan = st.selectbox("Plan Type", df["Plan_Type"].unique())
        spend = st.number_input("Monthly Spend (INR)", 500, 3000, 1200)
    with col2:
        txns = st.slider("Transactions (90D)", 0, 35, 10)
        sessions = st.slider("App Sessions (30D)", 0, 50, 15)
        days_inactive = st.slider("Days Since Last Activity", 0, 180, 30)
        tickets = st.slider("Support Tickets (90D)", 0, 10, 3)
        res_hours = st.slider("Avg Resolution Hours", 1.0, 45.0, 20.0)
    with col3:
        pay_fail = st.slider("Payment Failures (90D)", 0, 5, 1)
        sat_score = st.slider("Satisfaction Score (1-5)", 1.0, 5.0, 2.5)
        discount = st.slider("Discount Usage (%)", 0.0, 100.0, 20.0)
        autopay = st.selectbox("AutoPay Enabled", ["No", "Yes"])
        contract = st.selectbox("Contract Type", ["Monthly", "Quarterly", "Annual"])

    input_df = pd.DataFrame([{
        "Age": age, "Region": region, "Tenure_Months": tenure, "Plan_Type": plan,
        "Monthly_Spend_INR": spend, "Transactions_90D": txns, "App_Sessions_30D": sessions,
        "Days_Since_Last_Activity": days_inactive, "Support_Tickets_90D": tickets,
        "Avg_Resolution_Hours": res_hours, "Payment_Failures_90D": pay_fail,
        "Satisfaction_Score": sat_score, "Discount_Usage_Pct": discount,
        "AutoPay_Enabled": autopay, "Contract_Type": contract,
        "Tickets_Per_Tenure": tickets / (tenure + 1),
        "Spend_Per_Txn": spend / (txns + 1)
    }])

    prob = active_model.predict_proba(input_df)[0][1]
    st.markdown("---")
    if prob >= risk_threshold:
        st.error(f"### High Churn Risk: {prob*100:.1f}% (Threshold: {risk_threshold*100:.0f}%)")
    elif prob >= risk_threshold * 0.55:
        st.warning(f"### Medium Churn Risk: {prob*100:.1f}%")
    else:
        st.success(f"### Low Churn Risk: {prob*100:.1f}%")

    st.subheader("Recommended Retention Actions")
    recs = []
    if contract == "Monthly":
        recs.append("Offer a 15% discount to migrate from a Monthly plan to an Annual contract.")
    if autopay == "No":
        recs.append("Offer ₹100 cashback incentive to activate AutoPay and reduce payment friction.")
    if tickets >= 3 or sat_score < 3.0:
        recs.append("Escalate immediately to Priority Customer Support for service recovery.")
    if days_inactive >= 25:
        recs.append("Trigger an automated personalized re-engagement offer via app & email.")
    if pay_fail >= 1:
        recs.append("Send a friendly payment-method update reminder to prevent involuntary churn.")
    if not recs:
        recs.append("Customer is healthy. Enroll in loyalty rewards to maximize lifetime value.")
    for r in recs:
        st.write(f"- {r}")

with tab3:
    preds = (active_probs >= risk_threshold).astype(int)
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Accuracy", f"{accuracy_score(y_test, preds)*100:.1f}%")
    m2.metric("Precision", f"{precision_score(y_test, preds, zero_division=0)*100:.1f}%")
    m3.metric("Recall", f"{recall_score(y_test, preds, zero_division=0)*100:.1f}%")
    m4.metric("F1-Score", f"{f1_score(y_test, preds, zero_division=0)*100:.1f}%")
    m5.metric("Model ROC-AUC", f"{roc_auc_score(y_test, active_probs):.3f}")
    m6.metric("Legacy Baseline AUC", f"{roc_auc_score(y_test, prev_score_test):.3f}")

    st.subheader("Responsible AI Fairness Audit (Test Set)")
    fair_df = df.loc[X_test.index, ["Region", "Age_Group", "Churned_Flag"]].copy()
    fair_df["Predicted_High_Risk"] = preds

    c1, c2 = st.columns(2)
    with c1:
        reg_fair = fair_df.groupby("Region")[["Churned_Flag", "Predicted_High_Risk"]].mean().reset_index()
        fig_r = px.bar(reg_fair, x="Region", y=["Churned_Flag", "Predicted_High_Risk"], barmode="group", title="Actual Churn vs. Predicted High-Risk by Region")
        fig_r.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_r, use_container_width=True)
    with c2:
        age_fair = fair_df.groupby("Age_Group", observed=False)[["Churned_Flag", "Predicted_High_Risk"]].mean().reset_index()
        fig_a = px.bar(age_fair, x="Age_Group", y=["Churned_Flag", "Predicted_High_Risk"], barmode="group", title="Actual Churn vs. Predicted High-Risk by Age Group")
        fig_a.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_a, use_container_width=True)
