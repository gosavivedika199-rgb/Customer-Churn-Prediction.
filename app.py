
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# --------------------------------------------------
# 2. Load Trained Model
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "logistic_churn_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    model_loaded = True
except FileNotFoundError:
    st.error("Model file not found. Check the project folder.")
    model_loaded = False
except Exception as e:
    st.error(f"Error loading model: {e}")
    model_loaded = False

# --------------------------------------------------
# 3. Application Title
# --------------------------------------------------

st.title("Customer Churn Prediction")

st.write(
    "Predict whether a customer is likely to leave the company."
)

if model_loaded:
    st.success("Model loaded successfully!")

    # --------------------------------------------------
    # 4. Customer Input Form
    # --------------------------------------------------

    st.header("Enter Customer Details")

    with st.form("customer_form"):

        gender = st.selectbox(
            "Gender", ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Partner", ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents", ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12
        )

        phone_service = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

        submitted = st.form_submit_button(
            "Predict Churn"
        )

    # --------------------------------------------------
    # 5. Prediction
    # --------------------------------------------------

    if submitted:

        customer_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        try:
            prediction = model.predict(customer_data)[0]

            probabilities = model.predict_proba(customer_data)[0]

            # Find the probability corresponding to Churn = Yes
            classes = list(model.classes_)

            if "Yes" in classes:
                churn_index = classes.index("Yes")
            elif 1 in classes:
                churn_index = classes.index(1)
            else:
                raise ValueError(
                    "Could not identify the churn class in model.classes_."
                )

            churn_probability = probabilities[churn_index]

            # Display result
            st.subheader("Prediction Result")

            if prediction == "Yes" or prediction == 1:
                st.error(
                    "Customer is likely to leave (Churn)."
                )
            else:
                st.success(
                    "Customer is likely to stay."
                )

            st.write(
                f"Churn Probability: {churn_probability:.2%}"
            )

            st.progress(float(churn_probability))

        except Exception as e:
            st.error(f"Prediction error: {e}")
