import streamlit as st
import numpy as np
import joblib
import pandas as pd
import plotly.graph_objects as go

df = pd.read_csv("ecommerce_dataset.csv")

target = "Purchase"
X = df.drop(columns=[target])
y = df[target]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

st.set_page_config(page_title="Purchase Propensity Model", layout="centered")

st.title("🛍️ Customer Purchase Propensity Predictor")
st.write("Enter customer details to predict purchase likelihood.")

# ---------------- INPUT SECTION ---------------- #

time_on_site = st.number_input("Time on Site (seconds)", min_value=0, max_value=10000, value=0)
pages_viewed = st.number_input("Pages Viewed", min_value=0, max_value=100, value=0)
cart_additions = st.number_input("Cart Additions", min_value=0, max_value=50, value=0)
avg_order_value = st.number_input("Avg Order Value", min_value=0, max_value=10000, value=0)
ad_clicked = st.selectbox("Ad Clicked", ["Yes", "No"])
discount_viewed = st.selectbox("Discount Viewed", ["Yes", "No"])
previous_purchases = st.number_input("Previous Purchases", min_value=0, max_value=100, value=0)
session_duration = st.number_input("Session Duration (seconds)", min_value=0, max_value=10000, value=0)

gender = st.selectbox("Gender", ["Male", "Female"])
region = st.selectbox("Region", ["North", "South", "East", "West"])
device_type = st.selectbox("Device Type", ["Mobile", "Desktop", "Tablet"])

# ---------------- PREPROCESS ---------------- #

def preprocess_input():
    input_dict = {}

    # numeric
    input_dict["Time_on_Site"] = time_on_site
    input_dict["Pages_Viewed"] = pages_viewed
    input_dict["Cart_Additions"] = cart_additions
    input_dict["Avg_Order_Value"] = avg_order_value
    input_dict["Previous_Purchases"] = previous_purchases
    input_dict["Session_Duration"] = session_duration

    # convert binary
    input_dict["Ad_Clicked"] = 1 if ad_clicked == "Yes" else 0
    input_dict["Discount_Viewed"] = 1 if discount_viewed == "Yes" else 0

    # categorical (one-hot style)
    input_dict["Gender_Male"] = 1 if gender == "Male" else 0

    for r in ["North", "South", "East", "West"]:
        input_dict[f"Region_{r}"] = 1 if region == r else 0

    for d in ["Mobile", "Desktop", "Tablet"]:
        input_dict[f"Device_Type_{d}"] = 1 if device_type == d else 0

    df = pd.DataFrame([input_dict])

    # align with training features
    df = df.reindex(columns=feature_names, fill_value=0)

    return df

# ---------------- PREDICT BUTTON ---------------- #

if st.button("Predict Purchase Probability"):

    input_df = preprocess_input()

    # scale numeric columns safely
    numeric_cols = [
    "Time_on_Site",
    "Pages_Viewed",
    "Cart_Additions",
    "Previous_Purchases",
    "Session_Duration",
    "Avg_Order_Value"
]

    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

    # prediction
    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    prob_percent = round(prob * 100, 2)

    # ---------------- OUTPUT ---------------- #

    if prediction == 1:
        st.success("✅ This customer is likely to make a purchase!")
    else:
        st.error("❌ This customer is unlikely to make a purchase.")

    st.metric("Purchase Probability", f"{prob_percent}%")

    # ---------------- GAUGE CHART ---------------- #

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_percent,
        title={'text': "Purchase Probability"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "black"},
            'steps': [
                {'range': [0, 40], 'color': "red"},
                {'range': [40, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "green"}
            ],
        }
    ))

    st.plotly_chart(fig)

    # ---------------- BUSINESS LOGIC ---------------- #

    st.subheader("📊 Business Recommendation")

    if prob_percent > 70:
        st.write("Customer shows high purchase intent. Consider sending personalized offers or product recommendations.")
    elif prob_percent > 40:
        st.write("Customer shows medium interest. Use retargeting ads or limited-time discounts.")
    else:
        st.write("Customer shows low purchase intent. Focus on re-engagement campaigns or awareness ads.")