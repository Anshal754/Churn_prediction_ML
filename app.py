import gradio as gr
import pandas as pd
import joblib
import random
import numpy as np
import plotly.graph_objects as go

# ==============================
# Load Model & Preprocessor
# ==============================

model = joblib.load("churn_model.joblib")
preprocessor = joblib.load("preprocessor.joblib")
expected_columns = list(preprocessor.feature_names_in_)

# ==============================
# Prediction Function
# ==============================

def predict_churn(
    gender, SeniorCitizen, Partner, Dependents, tenure,
    PhoneService, MultipleLines, InternetService,
    OnlineSecurity, OnlineBackup, DeviceProtection,
    TechSupport, StreamingTV, StreamingMovies,
    Contract, PaperlessBilling, PaymentMethod,
    MonthlyCharges
):

    input_dict = {
        "customerID": f"DUMMY{random.randint(1000,9999)}",
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
    }

    df = pd.DataFrame([input_dict])
    df = df[expected_columns]

    processed = preprocessor.transform(df)
    probability = model.predict_proba(processed)[0][1]

    if probability < 0.3:
        risk = "🟢 LOW RISK"
    elif probability < 0.6:
        risk = "🟡 MEDIUM RISK"
    else:
        risk = "🔴 HIGH RISK"

    # ==============================
    # Gauge Chart
    # ==============================

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        title={'text': "Churn Probability (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'steps': [
                {'range': [0, 30], 'color': "lightgreen"},
                {'range': [30, 60], 'color': "yellow"},
                {'range': [60, 100], 'color': "salmon"}
            ],
        }
    ))

    return risk, gauge


# ==============================
# Feature Importance Plot
# ==============================

def feature_importance_plot():

    importances = model.feature_importances_
    indices = np.argsort(importances)[-15:]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=importances[indices],
        y=np.array(expected_columns)[indices],
        orientation='h'
    ))

    fig.update_layout(title="Top Feature Importances")
    return fig


# ==============================
# UI
# ==============================

with gr.Blocks(theme=gr.themes.Soft()) as app:

    gr.Markdown("# 🏢 Enterprise Customer Churn Intelligence Platform")

    with gr.Tab("🔮 Predict"):

        with gr.Row():

            with gr.Column():

                gender = gr.Dropdown(["Male", "Female"], label="Gender")
                SeniorCitizen = gr.Radio([0, 1], label="Senior Citizen (0=No, 1=Yes)")
                Partner = gr.Radio(["Yes", "No"], label="Has Partner?")
                Dependents = gr.Radio(["Yes", "No"], label="Has Dependents?")
                tenure = gr.Slider(0, 72, step=1, label="Tenure (Months)")

                PhoneService = gr.Radio(["Yes", "No"], label="Phone Service")
                MultipleLines = gr.Dropdown(["Yes", "No", "No phone service"], label="Multiple Lines")
                InternetService = gr.Dropdown(["DSL", "Fiber optic", "No"], label="Internet Service")

                OnlineSecurity = gr.Dropdown(["Yes", "No", "No internet service"], label="Online Security")
                OnlineBackup = gr.Dropdown(["Yes", "No", "No internet service"], label="Online Backup")
                DeviceProtection = gr.Dropdown(["Yes", "No", "No internet service"], label="Device Protection")
                TechSupport = gr.Dropdown(["Yes", "No", "No internet service"], label="Tech Support")
                StreamingTV = gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming TV")
                StreamingMovies = gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming Movies")

                Contract = gr.Dropdown(["Month-to-month", "One year", "Two year"], label="Contract Type")
                PaperlessBilling = gr.Radio(["Yes", "No"], label="Paperless Billing")

                PaymentMethod = gr.Dropdown(
                    ["Electronic check", "Mailed check",
                     "Bank transfer (automatic)",
                     "Credit card (automatic)"],
                    label="Payment Method"
                )

                MonthlyCharges = gr.Slider(0, 150, step=1, label="Monthly Charges")

                predict_btn = gr.Button("🚀 Analyze Customer")

            with gr.Column():

                risk_output = gr.Textbox(label="Risk Level")
                gauge_output = gr.Plot(label="Churn Probability")

        predict_btn.click(
            predict_churn,
            inputs=[
                gender, SeniorCitizen, Partner, Dependents, tenure,
                PhoneService, MultipleLines, InternetService,
                OnlineSecurity, OnlineBackup, DeviceProtection,
                TechSupport, StreamingTV, StreamingMovies,
                Contract, PaperlessBilling, PaymentMethod,
                MonthlyCharges
            ],
            outputs=[risk_output, gauge_output]
        )

    with gr.Tab("📈 Model Insights"):
        importance_plot = gr.Plot()
        gr.Button("Show Feature Importance").click(
            feature_importance_plot,
            outputs=importance_plot
        )

# ==============================
# Run
# ==============================

if __name__ == "__main__":
    app.launch()