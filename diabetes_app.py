import streamlit as st
import pandas as pd
from pycaret.classification import load_model, predict_model

# Load trained model
model = load_model("best_diabetes_model")

# Streamlit page config
st.set_page_config(page_title="🩺 Diabetes Prediction", layout="centered")

# Custom CSS for white background, white labels, blue sliders
st.markdown("""
    <style>
        .main { background-color: white; }
        [data-testid="stForm"] label {
            color: white !important;
            font-size: 18px !important;
            font-weight: bold;
        }
        .stButton > button {
            background-color: #007BFF;
            color: white;
            padding: 10px 24px;
            font-size: 16px;
            border-radius: 8px;
        }
        .stSlider > div > div {
            color: black !important;
        }
        section.main > div { background-color: white; }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("🩺 Diabetes Prediction App")
st.markdown("Provide your health information below:")

# Input form
with st.form("diabetes_form"):
    pregnancies = st.slider("🤰 Pregnancies", 0, 20, 2)
    glucose = st.slider("🩸 Glucose", 0, 200, 120)
    blood_pressure = st.slider("💓 Blood Pressure", 0, 150, 70)
    skin_thickness = st.slider("🧬 Skin Thickness", 0, 99, 20)
    insulin = st.slider("💉 Insulin", 0, 846, 79)
    bmi = st.slider("⚖️ BMI", 0.0, 67.1, 32.0, step=0.1)
    dpf = st.slider("🧪 Diabetes Pedigree Function", 0.0, 2.5, 0.5, step=0.01)
    age = st.slider("🎂 Age", 1, 100, 33)

    submitted = st.form_submit_button("🔍 Predict")

# Prediction logic
if submitted:
    input_data = pd.DataFrame([{
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age
    }])

    prediction = predict_model(model, data=input_data)
    label = int(prediction['prediction_label'].iloc[0])
    score = float(prediction['prediction_score'].iloc[0]) * 100

    if label == 1:
        st.error(f"🚨 **Prediction: Diabetic**\n\n📊 Confidence: {score:.2f}%")
    else:
        st.success(f"✅ **Prediction: Not Diabetic**\n\n📊 Confidence: {100 - score:.2f}%")
