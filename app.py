import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# ---------------- TRAIN MODEL (cached) ---------------- #

@st.cache_resource
def train_model():
    df = pd.read_csv("ecommerce_propensity_dataset.csv")

    target = "Purchase"
    X = df.drop(columns=[target])
    y = df[target]

    categorical_cols = ["Gender", "Region", "Device_Type", "Product_Category",
                        "Traffic_Source", "Weekend_Visit", "Loyalty_Member"]
    numerical_cols = ["Time_on_Site", "Pages_Viewed", "Cart_Additions",
                      "Previous_Purchases", "Session_Duration", "Avg_Order_Value"]

    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

    model = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42)
    model.fit(X_train, y_train)

    return model, scaler, feature_names

model, scaler, feature_names = train_model()

# ---------------- PAGE CONFIG ---------------- #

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
product_category = st.selectbox("Product Category", ["Electronics", "Sports", "Home", "Fashion", "Beauty"])
traffic_source = st.selectbox("Traffic Source", ["Organic Search", "Paid Ads", "Social Media", "Email", "Direct"])
weekend_visit = st.selectbox("Weekend Visit", ["Yes", "No"])
loyalty_member = st.selectbox("Loyalty Member", ["Yes", "No"])

# ---------------- PREPROCESS ---------------- #

def preprocess_input():
    input_dict = {
        "Time_on_Site": time_on_site,
        "Pages_Viewed": pages_viewed,
        "Cart_Additions": cart_additions,
        "Avg_Order_Value": avg_order_value,
        "Previous_Purchases": previous_purchases,
        "Session_Duration": session_duration,
        "Ad_Clicked": 1 if ad_clicked == "Yes" else 0,
        "Discount_Viewed": 1 if discount_viewed == "Yes" else 0,
        "Gender": gender,
        "Region": region,
        "Device_Type": device_type,
        "Product_Category": product_category,
        "Traffic_Source": traffic_source,
        "Weekend_Visit": 1 if weekend_visit == "Yes" else 0,
        "Loyalty_Member": 1 if loyalty_member == "Yes" else 0,
    }

    input_df = pd.DataFrame([input_dict])

    # One-hot encode same as training
    categorical_cols = ["Gender", "Region", "Device_Type", "Product_Category", "Traffic_Source"]
    input_df = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)

    # Align with training features
    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    return input_df

# ---------------- PREDICT BUTTON ---------------- #

if st.button("Predict Purchase Probability"):

    input_df = preprocess_input()

    numerical_cols = ["Time_on_Site", "Pages_Viewed", "Cart_Additions",
                      "Previous_Purchases", "Session_Duration", "Avg_Order_Value"]
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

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