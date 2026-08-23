import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Credit Score Predictor", page_icon="💳", layout="centered")

st.title("💳 Credit Score Prediction Portal")
st.write("Input applicant financial details to compute live credit risk classification.")

@st.cache_resource
def load_package():
    return joblib.load("CreditScore_Pipeline.pkl")

try:
    pkg = load_package()
    pipeline = pkg['pipeline']
    feature_cols = pkg['feature_cols']
    medians = pkg['medians']

    st.subheader("Applicant Details")

    col1, col2 = st.columns(2)
    
    with col1:
        annual_income = st.number_input("Annual Income ($)", value=15000.0, step=1000.0)
        outstanding_debt = st.number_input("Outstanding Debt ($)", value=8500.0, step=100.0)
        delay_days = st.number_input("Average Delay (Days)", value=45, step=1)
        num_credit_card = st.number_input("Number of Credit Cards", value=9, step=1)

    with col2:
        monthly_salary = st.number_input("Monthly Salary ($)", value=1200.0, step=100.0)
        interest_rate = st.number_input("Interest Rate (%)", value=24.0, step=0.5)
        num_bank_accounts = st.number_input("Number of Bank Accounts", value=6, step=1)
        credit_utilization = st.number_input("Credit Utilization (%)", value=85.0, step=1.0)

    if st.button("Predict Credit Risk", type="primary", use_container_width=True):
        # Create full feature vector initialized with dataset medians
        input_dict = {col: medians.get(col, 0) for col in feature_cols}

        # Inject Streamlit user inputs
        user_updates = {
            'Annual_Income': annual_income,
            'Monthly_Inhand_Salary': monthly_salary,
            'Outstanding_Debt': outstanding_debt,
            'Interest_Rate': interest_rate,
            'Num_Credit_Card': num_credit_card,
            'Num_Bank_Accounts': num_bank_accounts,
            'Delay_from_due_date': delay_days,
            'Credit_Utilization_Ratio': credit_utilization
        }

        for k, v in user_updates.items():
            if k in input_dict:
                input_dict[k] = float(v)

        input_df = pd.DataFrame([input_dict])[feature_cols]

        prediction = pipeline.predict(input_df)[0]
        
        try:
            probabilities = pipeline.predict_proba(input_df)[0]
            confidence = max(probabilities) * 100
        except Exception:
            confidence = None

        st.divider()
        st.subheader("Prediction Output")

        pred_str = str(prediction).strip().lower()
        
        if pred_str in ['2', 'good', '2.0']:
            st.success("🟢 **Credit Rating: GOOD** (Low Risk)")
        elif pred_str in ['0', 'poor', 'bad', '0.0']:
            st.error("🔴 **Credit Rating: POOR** (High Risk)")
        else:
            st.warning("🟡 **Credit Rating: STANDARD** (Moderate Risk)")

        if confidence:
            st.caption(f"Model Confidence: {confidence:.1f}%")

except Exception as e:
    st.error(f"Error executing prediction: {e}")