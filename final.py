import streamlit as st
import pandas as pd
import numpy as np
import pickle


model_columns = pickle.load(open("model_columns.pkl", "rb"))
model = pickle.load(open("xgb_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

print("len(model_columns):", len(model_columns))
print("scaler.n_features_in_:", scaler.n_features_in_)

def make_prediction(user_data: dict):
    
    df = pd.DataFrame([user_data])          

    
    df = pd.get_dummies(df)

    
    df = df.reindex(columns=model_columns, fill_value=0)

    
    X = df.to_numpy()

    
    X_scaled = scaler.transform(X)
    pred = model.predict(X_scaled)[0]

    
    try:
        prob = model.predict_proba(X_scaled)[0][1]
    except AttributeError:
        prob = None

    return pred, prob

st.set_page_config(page_title="Employee Attrition Prediction", layout="centered")
st.title("🔍 Employee Attrition Prediction App")
st.write("Fill the employee details below to check the attrition chances.")


age = st.number_input("Age", 18, 60, 30)
monthly_income = st.number_input("Monthly Income", 1000, 200000, 30000)
years_at_company = st.number_input("Years at Company", 0, 40, 5)


overtime = st.selectbox("OverTime", ["Yes", "No"])
job_role = st.selectbox(
    "Job Role",
    [
        "Sales Executive", "Research Scientist", "Laboratory Technician",
        "Manufacturing Director", "Healthcare Representative", "Manager",
        "Sales Representative", "Research Director", "Human Resources",
    ],
)
marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])


user_data = {
    "Age": age,
    "MonthlyIncome": monthly_income,
    "YearsAtCompany": years_at_company,
    "OverTime": overtime,
    "JobRole": job_role,
    "MaritalStatus": marital_status,
    
}


if st.button("Predict Attrition"):
    pred, prob = make_prediction(user_data)

    
    if prob is not None:
        if pred == 1:
            st.error(f"High Attrition Risk — Probability: {prob * 100:.2f}%")
        else:
            st.success(f"Employee likely to stay — Confidence: {(1 - prob) * 100:.2f}%")
    else:
        if pred == 1:
            st.error("High Attrition Risk")
        else:
            st.success("Employee likely to stay")
