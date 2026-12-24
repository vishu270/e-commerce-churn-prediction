import streamlit as st
import pandas as pd
import joblib


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

.title {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #6b7280;
    font-size: 18px;
    margin-bottom: 30px;
}

.card {
    padding: 25px;
    border-radius: 15px;
    background-color: white;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load("final_model.pkl")


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="title">📊 Customer Churn Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict whether a customer is likely to churn</div>',
    unsafe_allow_html=True
)


# =========================================================
# CUSTOMER INFORMATION
# =========================================================

st.markdown(
    '<div class="card"><h2>👤 Customer Information</h2>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)


# ---------------- LEFT COLUMN ----------------

with col1:

    tenure = st.number_input(
        "Tenure",
        min_value=0.0,
        value=10.0
    )

    warehouse_to_home = st.number_input(
        "Warehouse To Home",
        min_value=0.0,
        value=15.0
    )

    devices = st.number_input(
        "Number Of Devices Registered",
        min_value=1,
        value=3
    )

    satisfaction = st.slider(
        "Satisfaction Score",
        min_value=1,
        max_value=5,
        value=3
    )

    addresses = st.number_input(
        "Number Of Addresses",
        min_value=1,
        value=2
    )


# ---------------- RIGHT COLUMN ----------------

with col2:

    preferred_category = st.selectbox(
        "Preferred Order Category",
        [
            "Laptop & Accessory",
            "Mobile Phone",
            "Mobile",
            "Fashion",
            "Grocery",
            "Others"
        ]
    )

    marital_status = st.selectbox(
        "Marital Status",
        [
            "Single",
            "Married",
            "Divorced",
            "Inactive"
        ]
    )

    complaint = st.selectbox(
        "Complaint Raised?",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    days_since_order = st.number_input(
        "Days Since Last Order",
        min_value=0.0,
        value=5.0
    )

    cashback = st.number_input(
        "Cashback Amount",
        min_value=0.0,
        value=150.0
    )


st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# PREDICTION BUTTON
# =========================================================

st.markdown("### 🔮 Prediction")

predict_button = st.button(
    "Predict Customer Churn",
    use_container_width=True
)


# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    # -----------------------------------------------------
    # CREATE RAW INPUT DATAFRAME
    # -----------------------------------------------------

    input_data = pd.DataFrame({
        "Tenure": [tenure],
        "WarehouseToHome": [warehouse_to_home],
        "NumberOfDeviceRegistered": [devices],
        "PreferedOrderCat": [preferred_category],
        "SatisfactionScore": [satisfaction],
        "MaritalStatus": [marital_status],
        "NumberOfAddress": [addresses],
        "Complain": [complaint],
        "DaySinceLastOrder": [days_since_order],
        "CashbackAmount": [cashback]
    })


    # -----------------------------------------------------
    # HANDLE MISSING VALUES
    # -----------------------------------------------------

    input_data["Tenure"] = input_data["Tenure"].fillna(0)
    input_data["WarehouseToHome"] = input_data["WarehouseToHome"].fillna(0)
    input_data["DaySinceLastOrder"] = input_data["DaySinceLastOrder"].fillna(0)


    # -----------------------------------------------------
    # ONE-HOT ENCODING
    # -----------------------------------------------------

    input_data = pd.get_dummies(
        input_data,
        columns=[
            "PreferedOrderCat",
            "MaritalStatus"
        ],
        dtype=int
    )


    # -----------------------------------------------------
    # MATCH TRAINING FEATURES
    # -----------------------------------------------------

    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )


    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    prediction = model.predict(input_data)[0]


    # -----------------------------------------------------
    # PREDICTION PROBABILITY
    # -----------------------------------------------------

    if hasattr(model, "predict_proba"):

        probability = model.predict_proba(input_data)[0]

        churn_probability = probability[1] * 100

    else:

        churn_probability = None


    # =====================================================
    # RESULT
    # =====================================================

    st.markdown("## Result")


    if prediction == 1:

        st.error(
            "🔴 High Churn Risk — Customer is likely to churn."
        )

        if churn_probability is not None:

            st.metric(
                "Churn Probability",
                f"{churn_probability:.2f}%"
            )


    else:

        st.success(
            "🟢 Low Churn Risk — Customer is likely to stay."
        )

        if churn_probability is not None:

            st.metric(
                "Churn Probability",
                f"{churn_probability:.2f}%"
            )