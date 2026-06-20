import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from reportlab.pdfgen import canvas
import tempfile
import os

# ==================================================
# PAGE CONFIG (MUST BE FIRST STREAMLIT COMMAND)
# ==================================================
st.set_page_config(
    page_title="Credit Scoring Dashboard",
    page_icon="🏦",
    layout="wide"
)

# ==================================================
# LOGIN SYSTEM
# ==================================================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.title("🏦 Bank Admin Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):

        if username == "admin" and password == "admin123":
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Invalid Username or Password")

    st.stop()

# ==================================================
# LOAD MODEL
# ==================================================
try:
    model = joblib.load("models/credit_scoring_model.pkl")
except:
    st.error("Model file not found!")
    st.stop()

# ==================================================
# DARK THEME CSS
# ==================================================
st.markdown("""
<style>

.stApp{
    background-color:#0e1117;
    color:white;
}

h1,h2,h3,h4,h5,h6{
    color:white;
}

[data-testid="stSidebar"]{
    background-color:#161b22;
}

.stButton > button{
    width:100%;
    height:50px;
    border-radius:10px;
    font-size:18px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================
st.markdown(
    "<h1 style='text-align:center;'>🏦 Smart Credit Risk Assessment System</h1>",
    unsafe_allow_html=True
)

st.markdown("---")

# ==================================================
# KPI CARDS
# ==================================================
k1, k2, k3, k4 = st.columns(4)

k1.metric("Model", "Logistic Regression")
k2.metric("Features", "9")
k3.metric("Records", "1000")
k4.metric("Status", "Active")

st.markdown("---")

# ==================================================
# SIDEBAR INPUTS
# ==================================================
st.sidebar.header("Customer Information")

age = st.sidebar.slider("Age", 18, 100, 30)

sex_text = st.sidebar.selectbox(
    "Gender",
    ["Male", "Female"]
)

job = st.sidebar.selectbox(
    "Job Level",
    [0, 1, 2, 3]
)

housing_text = st.sidebar.selectbox(
    "Housing",
    ["Own", "Rent", "Free"]
)

saving_text = st.sidebar.selectbox(
    "Saving Account",
    ["Little", "Moderate", "Quite Rich", "Rich"]
)

checking_text = st.sidebar.selectbox(
    "Checking Account",
    ["Little", "Moderate", "Rich"]
)

credit_amount = st.sidebar.number_input(
    "Credit Amount",
    min_value=0,
    value=5000
)

duration = st.sidebar.slider(
    "Duration (Months)",
    1,
    72,
    24
)

purpose_text = st.sidebar.selectbox(
    "Purpose",
    [
        "radio/TV",
        "education",
        "car",
        "business",
        "furniture/equipment"
    ]
)

# ==================================================
# ENCODING
# ==================================================
sex = 1 if sex_text == "Male" else 0

housing_map = {
    "Free": 0,
    "Own": 1,
    "Rent": 2
}

saving_map = {
    "Little": 0,
    "Moderate": 1,
    "Quite Rich": 2,
    "Rich": 3
}

checking_map = {
    "Little": 0,
    "Moderate": 1,
    "Rich": 2
}

purpose_map = {
    "radio/TV": 0,
    "education": 1,
    "car": 2,
    "business": 3,
    "furniture/equipment": 4
}

housing = housing_map[housing_text]
saving_accounts = saving_map[saving_text]
checking_account = checking_map[checking_text]
purpose = purpose_map[purpose_text]

# ==================================================
# TABS
# ==================================================
tab1, tab2, tab3 = st.tabs([
    "📊 Dashboard",
    "📈 Analytics",
    "📄 Reports"
])

# ==================================================
# DASHBOARD TAB
# ==================================================
with tab1:

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Age", age)
    col2.metric("Credit Amount", f"${credit_amount}")
    col3.metric("Duration", f"{duration} M")
    col4.metric("Job", job)

    if st.button("🔍 Predict Credit Risk"):

        customer = pd.DataFrame({
            "Age": [age],
            "Sex": [sex],
            "Job": [job],
            "Housing": [housing],
            "Saving accounts": [saving_accounts],
            "Checking account": [checking_account],
            "Credit amount": [credit_amount],
            "Duration": [duration],
            "Purpose": [purpose]
        })

        prediction = model.predict(customer)

        probability = model.predict_proba(customer)[0]

        low_risk = probability[0] * 100
        high_risk = probability[1] * 100

        st.session_state["prediction"] = prediction[0]
        st.session_state["low_risk"] = low_risk
        st.session_state["high_risk"] = high_risk
        st.session_state["customer"] = customer

        if prediction[0] == 1:
            st.error(f"⚠ HIGH CREDIT RISK ({high_risk:.2f}%)")
        else:
            st.success(f"✅ LOW CREDIT RISK ({low_risk:.2f}%)")

# ==================================================
# ANALYTICS TAB
# ==================================================
with tab2:

    if "high_risk" in st.session_state:

        low_risk = st.session_state["low_risk"]
        high_risk = st.session_state["high_risk"]

        st.subheader("Risk Probability")

        pie_data = pd.DataFrame({
            "Risk": ["Low Risk", "High Risk"],
            "Percentage": [low_risk, high_risk]
        })

        pie_fig = px.pie(
            pie_data,
            values="Percentage",
            names="Risk",
            title="Risk Probability Distribution"
        )

        st.plotly_chart(pie_fig, use_container_width=True)

        st.subheader("Risk Score Gauge")

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=high_risk,
            title={"text": "Risk Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "steps": [
                    {"range": [0, 40], "color": "green"},
                    {"range": [40, 70], "color": "yellow"},
                    {"range": [70, 100], "color": "red"}
                ]
            }
        ))

        st.plotly_chart(gauge, use_container_width=True)

        st.subheader("Credit Amount Analysis")

        bar = go.Figure()

        bar.add_bar(
            x=["Credit Amount"],
            y=[credit_amount]
        )

        bar.add_hline(
            y=4000,
            line_dash="dash",
            annotation_text="Risk Threshold"
        )

        st.plotly_chart(bar, use_container_width=True)

# ==================================================
# REPORT TAB
# ==================================================
with tab3:

    if "high_risk" in st.session_state:

        st.subheader("AI Explanation")

        explanations = []

        if credit_amount > 4000:
            explanations.append(
                "High credit amount increases risk."
            )

        if duration > 24:
            explanations.append(
                "Long repayment duration increases risk."
            )

        if age < 25:
            explanations.append(
                "Young applicants may have limited credit history."
            )

        if len(explanations) == 0:
            explanations.append(
                "Customer profile appears stable."
            )

        for item in explanations:
            st.write("•", item)

        pdf_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        )

        c = canvas.Canvas(pdf_file.name)

        c.drawString(
            100,
            800,
            "Credit Risk Report"
        )

        c.drawString(
            100,
            770,
            f"Age: {age}"
        )

        c.drawString(
            100,
            740,
            f"Credit Amount: {credit_amount}"
        )

        c.drawString(
            100,
            710,
            f"Duration: {duration}"
        )

        c.drawString(
            100,
            680,
            f"Risk Score: {st.session_state['high_risk']:.2f}%"
        )

        c.save()

        with open(pdf_file.name, "rb") as f:

            st.download_button(
                "📄 Download Report",
                f,
                file_name="credit_report.pdf",
                mime="application/pdf"
            )

    else:
        st.info("Make a prediction first.")