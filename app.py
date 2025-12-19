import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="Taste Sense Prediction", layout="centered")

st.title("🍽️ Taste Sense Prediction (KNN)")
st.caption("Predict preferred taste based on lifestyle factors")

# Load model and encoders
with open("taste_sense_model.pkl", "rb") as f:
    data = pickle.load(f)

model = data["model"]
encoders = data["encoders"]

# User inputs
age = st.number_input("Age", min_value=1, max_value=100, value=18)

sleep_cycle = st.selectbox(
    "Sleep Cycle",
    encoders["sleep_cycle"].classes_
)

exercise = st.selectbox(
    "Exercise Habits",
    encoders["exercise_habits"].classes_
)

climate = st.selectbox(
    "Climate Zone",
    encoders["climate_zone"].classes_
)

history = st.selectbox(
    "Historical Cuisine Exposure",
    encoders["historical_cuisine_exposure"].classes_
)

if st.button("Predict Taste"):
    # Encode inputs
    sleep_enc = encoders["sleep_cycle"].transform([sleep_cycle])[0]
    exercise_enc = encoders["exercise_habits"].transform([exercise])[0]
    climate_enc = encoders["climate_zone"].transform([climate])[0]
    history_enc = encoders["historical_cuisine_exposure"].transform([history])[0]

    user_data = [[age, sleep_enc, exercise_enc, climate_enc, history_enc]]

    pred_encoded = model.predict(user_data)[0]
    pred_taste = encoders["preferred_taste"].inverse_transform([pred_encoded])[0]

    st.success(f"Predicted Preferred Taste: **{pred_taste}**")
