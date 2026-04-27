
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, classification_report

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

model = joblib.load("models/fraud_model.pkl")
required_columns = model.feature_names_in_
amount_scaler = joblib.load("models/amount_scaler.pkl")
time_scaler = joblib.load("models/time_scaler.pkl")

st.markdown("""
<style>
.metric-card {
    background-color: #161B22;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #30363D;
}
.metric-title {
    font-size: 15px;
    color: #AAB2C0;
}
.metric-value {
    font-size: 34px;
    font-weight: 800;
    color: #FFFFFF;
}
.red-text { color: #FF4B4B; }
.green-text { color: #22C55E; }
.warning-box {
    background-color: #2A1111;
    border-left: 5px solid #FF4B4B;
    padding: 18px;
    border-radius: 10px;
}
.success-box {
    background-color: #102A18;
    border-left: 5px solid #22C55E;
    padding: 18px;
    border-radius: 10px;
}
.info-box {
    background-color: #111827;
    border-left: 5px solid #3B82F6;
    padding: 18px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("💳 Credit Card Fraud Detection System")
st.write("Senior-level machine learning dashboard for detecting suspicious credit card transactions using risk scoring and threshold-based fraud alerts.")

st.markdown("""
<div class="info-box">
<b>Model Type:</b> Random Forest (Class Imbalance handled using SMOTE)<br>
<b>Focus:</b> High Recall to minimize missed fraud transactions<br>
<b>Business Goal:</b> Identify high-risk transactions and reduce financial loss.
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload transaction CSV file", type=["csv"])
st.subheader("⚡ Test Single Transaction")

amount = st.number_input("Transaction Amount", value=100.0)
time = st.number_input("Transaction Time", value=1000.0)

if st.button("Predict Single Transaction"):
    sample = pd.DataFrame([{
        "Time": time,
        "Amount": amount
    }])

    sample["scaled_amount"] = amount_scaler.transform(sample[["Amount"]])
    sample["scaled_time"] = time_scaler.transform(sample[["Time"]])
    sample = sample.drop(["Amount","Time"], axis=1)

    for col in required_columns:
        if col not in sample.columns:
            sample[col] = 0

    sample = sample[required_columns]

    prob = model.predict_proba(sample)[0][1]

    st.success(f"Fraud Probability: {round(prob*100,2)}%")

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)

    st.subheader("📌 Uploaded Data Preview")
    st.dataframe(raw_df.head(), use_container_width=True)

    df = raw_df.copy()

    if "Amount" in df.columns and "Time" in df.columns:
        df["scaled_amount"] = amount_scaler.transform(df[["Amount"]])
        df["scaled_time"] = time_scaler.transform(df[["Time"]])
        df = df.drop(["Amount", "Time"], axis=1)

    if "Class" in df.columns:
        actual_labels = raw_df["Class"]
        df = df.drop("Class", axis=1)
    else:
        actual_labels = None

    required_columns = list(model.feature_names_in_)

    missing_cols = [col for col in required_columns if col not in df.columns]
    extra_cols = [col for col in df.columns if col not in required_columns]

    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
        st.stop()

    if extra_cols:
        df = df.drop(columns=extra_cols)

    df = df[required_columns]

    threshold = st.slider(
        "Fraud Detection Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05
    )

    probabilities = model.predict_proba(df)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    result_df = raw_df.copy()
    result_df["Fraud_Probability"] = probabilities
    result_df["Prediction"] = predictions
    result_df["Risk_Level"] = result_df["Prediction"].map({
        0: "Normal",
        1: "High Risk / Fraud"
    })

    total_transactions = len(result_df)
    fraud_count = int(result_df["Prediction"].sum())
    normal_count = total_transactions - fraud_count
    fraud_rate = round((fraud_count / total_transactions) * 100, 2)

    st.subheader("📊 Executive Summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Transactions</div>
            <div class="metric-value">{total_transactions:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Normal Transactions</div>
            <div class="metric-value green-text">{normal_count:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Fraud Alerts</div>
            <div class="metric-value red-text">{fraud_count:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Fraud Rate</div>
            <div class="metric-value red-text">{fraud_rate}%</div>
        </div>
        """, unsafe_allow_html=True)

    if fraud_count > 0:
        st.markdown(f"""
        <div class="warning-box">
        <b>Risk Insight:</b> The system flagged <b>{fraud_count:,}</b> transactions as high-risk.
        At threshold <b>{threshold}</b>, fraud alert rate is <b>{fraud_rate}%</b>.
        In fraud detection, recall is important because missing fraud can cause financial loss.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="success-box">
        <b>Risk Insight:</b> No high-risk fraud transaction was detected.
        </div>
        """, unsafe_allow_html=True)

    st.subheader("📈 Fraud Analytics")

    chart_col1, chart_col2 = st.columns(2)

    chart_data = pd.DataFrame({
        "Status": ["Normal", "Fraud"],
        "Count": [normal_count, fraud_count]
    })

    with chart_col1:
        fig_pie = px.pie(
            chart_data,
            names="Status",
            values="Count",
            title="Transaction Risk Distribution",
            hole=0.45
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart_col2:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=fraud_rate,
            title={"text": "Fraud Alert Rate (%)"},
            gauge={
                "axis": {"range": [0, 10]},
                "bar": {"color": "red"},
                "steps": [
                    {"range": [0, 1], "color": "#1F2937"},
                    {"range": [1, 5], "color": "#78350F"},
                    {"range": [5, 10], "color": "#7F1D1D"}
                ],
            }
        ))
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.subheader("🧠 Model Explainability: Top Important Features")
    

    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "Feature": required_columns,
            "Importance": model.feature_importances_
        }).sort_values(by="Importance", ascending=False).head(10)

        fig_imp = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 10 Features Influencing Fraud Prediction"
        )
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_imp, use_container_width=True)
        top_feature = importance_df.iloc[0]["Feature"]

        st.markdown(f"""
        <div class="warning-box">
        <b>Key Risk Driver:</b> {top_feature} has highest impact on fraud detection.
        This indicates a strong hidden pattern in transaction behavior.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
        <b>Interpretation:</b> V1–V28 are anonymized PCA features, so they represent hidden transaction behavior patterns rather than direct business fields.
        </div>
        """, unsafe_allow_html=True)

    st.subheader("🚨 High Risk Transactions")

    high_risk_df = result_df[result_df["Prediction"] == 1].sort_values(
        by="Fraud_Probability",
        ascending=False
    )

    if len(high_risk_df) > 0:
        st.dataframe(high_risk_df.head(100), use_container_width=True)
    else:
        st.success("No high-risk fraud transactions detected.")

    if actual_labels is not None:
        st.subheader("🎯 Actual vs Predicted Fraud Comparison")
        precision = classification_report(actual_labels, predictions, output_dict=True)["1"]["precision"]
        recall = classification_report(actual_labels, predictions, output_dict=True)["1"]["recall"]

        st.markdown(f"""
        <div class="info-box">
        <b>Model Performance Insight:</b><br>
        Precision: {round(precision,2)} → Kitni predictions sahi fraud nikli<br>
        Recall: {round(recall,2)} → Kitna fraud pakda gaya<br><br>

        <b>Business Meaning:</b> High recall = kam fraud miss hoga (critical for banks)
        </div>
        """, unsafe_allow_html=True)

        actual_fraud = int((actual_labels == 1).sum())
        predicted_fraud = int((predictions == 1).sum())

        col_a, col_b = st.columns(2)
        col_a.metric("Actual Fraud Cases", actual_fraud)
        col_b.metric("Predicted Fraud Alerts", predicted_fraud)

        st.subheader("📊 Model Evaluation")

        cm = confusion_matrix(actual_labels, predictions)

        eval_col1, eval_col2 = st.columns(2)

        with eval_col1:
            st.write("Confusion Matrix")
            st.write(cm)
            import seaborn as sns
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="coolwarm", ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

        with eval_col2:
            st.write("Classification Report")
            st.text(classification_report(actual_labels, predictions))

    st.subheader("🎯 Threshold Optimization")

    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6]
    results = []

    for t in thresholds:
        preds = (probabilities >= t).astype(int)
        frauds = int(preds.sum())
        results.append({
            "Threshold": t,
            "Fraud Alerts": frauds
        })

    threshold_df = pd.DataFrame(results)

    st.dataframe(threshold_df, use_container_width=True)

    fig_threshold = px.line(
        threshold_df,
        x="Threshold",
        y="Fraud Alerts",
        markers=True,
        title="Fraud Alerts vs Threshold"
    )

    st.plotly_chart(fig_threshold, use_container_width=True)

    st.subheader("📄 Complete Prediction Results")
    st.dataframe(result_df, use_container_width=True)

    csv = result_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Prediction Report",
        data=csv,
        file_name="fraud_detection_results.csv",
        mime="text/csv"
    )

else:
    st.info("Upload a CSV file to start fraud detection.")

