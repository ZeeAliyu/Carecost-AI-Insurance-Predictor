import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Set page title and styling
st.set_page_config(page_title="CareCost_AI", layout="centered")
st.subheader("Predict Annual Medical Insurance Charges")
# 1. Load our saved artifacts dynamically (using consistent pkl/joblib files)
loaded_model = joblib.load('medical_insurance_cost_prediction.pkl')
loaded_scaler = joblib.load('insurance_scaler.pkl')
feature_cols = joblib.load('model_columns.pkl')

st.title("🏥 CareCost AI: Medical Insurance Cost Predictor")
st.write("Input individual demographic and lifestyle factors to predict annual healthcare cost.")

# 2. Input controls using Streamlit components
age = st.slider("Age", 18, 100, 30)
sex = st.radio("Sex", ["Male", "Female"], index=1)
bmi = st.slider("BMI", 15.0, 60.0, 25.0, 0.1)
children = st.slider("Number of Children", 0, 5, 0)
smoker = gr_smoker = st.radio("Smoker", ["Yes", "No"], index=1)
region = st.selectbox("US Region", ["Northeast", "Northwest", "Southeast", "Southwest"])

# Predict Button
if st.button("Get Cost Estimate"):
    # 3. Structure raw input into a DataFrame
    input_data = pd.DataFrame([[age, sex.lower(), bmi, children, smoker.lower(), region.lower()]],
                              columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region'])

    # 4. One-hot encode using pandas
    input_encoded = pd.get_dummies(input_data, columns=['sex', 'smoker', 'region'])

    # 5. Dynamically align input columns with saved training columns
    for col in feature_cols:
        if col not in input_encoded.columns:
            input_encoded[col] = 0

    # Order columns exactly as expected by the model
    input_encoded = input_encoded[feature_cols]

    # 6. Scale continuous features
    input_encoded[['age', 'bmi', 'children']] = loaded_scaler.transform(input_encoded[['age', 'bmi', 'children']])

    # 7. Predict
    prediction = loaded_model.predict(input_encoded)[0]
    
    st.success(f"### Estimated Annual Medical Cost: ${prediction:,.2f}")
    print("app.py has been created successfully")
