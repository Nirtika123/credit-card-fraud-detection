import streamlit as st
import pandas as pd
import joblib


# -----------------------------------------
# 1. Load trained model and scaler
# -----------------------------------------

model = joblib.load("fraud_detection_model.pkl")
scaler = joblib.load("scaler.pkl")


# -----------------------------------------
# 2. Page settings
# -----------------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳"
)


# -----------------------------------------
# 3. Title
# -----------------------------------------

st.title("💳 Credit Card Fraud Detection")

st.write(
    "Enter transaction details to predict "
    "whether the transaction is legitimate or fraudulent."
)


# -----------------------------------------
# 4. Transaction Time
# -----------------------------------------

time = st.number_input(
    "Transaction Time",
    value=0.0
)


# -----------------------------------------
# 5. V1 to V28
# -----------------------------------------

v_features = {}

for i in range(1, 29):

    v_features[f"V{i}"] = st.number_input(
        f"V{i}",
        value=0.0
    )


# -----------------------------------------
# 6. Transaction Amount
# -----------------------------------------

amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=100.0
)


# -----------------------------------------
# 7. Prediction button
# -----------------------------------------

if st.button("🔍 Predict Fraud"):

    # Create input data
    input_data = {
        "Time": time
    }

    input_data.update(v_features)

    input_data["Amount"] = amount


    # Convert input into DataFrame
    input_df = pd.DataFrame([input_data])


    # -----------------------------------------
    # 8. Scale the transaction
    # -----------------------------------------

    input_scaled = scaler.transform(input_df)


    # -----------------------------------------
    # 9. Get fraud probability
    # -----------------------------------------

    probability = model.predict_proba(
        input_scaled
    )[0][1]


    # Convert probability to percentage
    fraud_probability = probability * 100


    # -----------------------------------------
    # 10. Decision threshold
    # -----------------------------------------

    threshold = 0.70


    # -----------------------------------------
    # 11. Display result
    # -----------------------------------------

    if probability >= threshold:

        st.error(
            "⚠️ Potential Fraud Detected"
        )

    else:

        st.success(
            "✅ Transaction Appears Legitimate"
        )


    # Display probability
    st.metric(
        "Fraud Probability",
        f"{fraud_probability:.2f}%"
    )