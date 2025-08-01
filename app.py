import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from joblib import load
import os

# === Load the Model ===
model_path = os.path.join("energy_app", "forecast_model.pkl")
if os.path.exists(model_path):
    model = load(model_path)
else:
    st.error(f"Model file not found at {model_path}")
    st.stop()

# === Streamlit Page Settings ===
st.set_page_config(page_title="Energy Consumption Predictor", layout="centered")
st.title("🏡 Household Energy Consumption Predictor")
st.write("Estimate hourly energy usage based on environmental and behavioral inputs.")

# === Load Dataset ===
st.subheader("📂 Historical Energy Data")
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file, parse_dates=["timestamp"])
    st.dataframe(df.head())

    # === Prepare Features for Prediction ===
    feature_cols = ["temperature", "outside_temperature", "device_usage", "timestamp"]
    df["hour"] = df["timestamp"].dt.hour
    df["weekday"] = df["timestamp"].dt.weekday

    input_features = df[["temperature", "outside_temperature", "device_usage", "hour", "weekday"]]

    try:
        # === Make Predictions ===
        df["predicted_consumption"] = model.predict(input_features)

        # === Line Chart: Actual vs Predicted ===
        st.subheader("📈 Actual vs Predicted Energy Consumption Over Time")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(df["timestamp"], df["energy_consumption"], label="Actual", color="blue")
        ax.plot(df["timestamp"], df["predicted_consumption"], label="Predicted", color="orange", linestyle="--")
        ax.set_xlabel("Time")
        ax.set_ylabel("Energy (kWh)")
        ax.set_title("Energy Consumption Over Time")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

        # === Error Metrics ===
        st.subheader("📊 Prediction Accuracy")
        from sklearn.metrics import mean_absolute_error, mean_squared_error

        mae = mean_absolute_error(df["energy_consumption"], df["predicted_consumption"])
        rmse = mean_squared_error(df["energy_consumption"], df["predicted_consumption"], squared=False)

        st.metric("Mean Absolute Error (MAE)", f"{mae:.2f}")
        st.metric("Root Mean Squared Error (RMSE)", f"{rmse:.2f}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# === Footer ===
st.caption("Model loaded from 'energy_app/forecast_model.pkl'. Prediction powered by your trained pipeline.")