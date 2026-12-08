
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------
# 1. Load Model and Dataset
# --------------------------------

model = joblib.load("car_price_model.pkl")
df = pd.read_csv("car data.csv")

# Original feature columns
feature_columns = list(model.feature_names_in_)

# --------------------------------
# 2. Streamlit App
# --------------------------------

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

st.title("🚗 Car Price Prediction")
st.write("Predict the selling price of your used car.")

st.divider()

# --------------------------------
# 3. User Inputs
# --------------------------------

st.subheader("Enter Car Details")

col1, col2 = st.columns(2)

with col1:

    year = st.number_input(
        "Manufacturing Year",
        min_value=2000,
        max_value=2026,
        value=2018
    )

    present_price = st.number_input(
        "Present Price (Lakhs)",
        min_value=0.0,
        value=5.0,
        step=0.5
    )

    driven_kms = st.number_input(
        "Driven Kilometers",
        min_value=0,
        value=30000
    )

    car_name = st.selectbox(
        "Car Name",
        sorted(df["Car_Name"].dropna().unique())
    )

with col2:

    fuel_type = st.selectbox(
        "Fuel Type",
        ["CNG", "Diesel", "Petrol"]
    )

    selling_type = st.selectbox(
        "Selling Type",
        ["Dealer", "Individual"]
    )

    transmission = st.selectbox(
        "Transmission",
        ["Manual", "Automatic"]
    )

    owner = st.selectbox(
        "Owner",
        [0, 1, 3]
    )

st.divider()

# --------------------------------
# 4. Prediction
# --------------------------------

if st.button("Predict Car Price", use_container_width=True):

    # Create input with exact training columns
    input_data = pd.DataFrame(
        np.zeros((1, len(feature_columns))),
        columns=feature_columns
    )

    # Numerical and manually encoded features
    input_data["Year"] = year
    input_data["Present_Price"] = present_price
    input_data["Driven_kms"] = driven_kms

    input_data["Selling_type"] = (
        0 if selling_type == "Dealer" else 1
    )

    input_data["Transmission"] = (
        0 if transmission == "Manual" else 1
    )

    input_data["Owner"] = owner

    # Fuel Type One-Hot Encoding
    fuel_column = f"Fuel_Type_{fuel_type}"

    if fuel_column in input_data.columns:
        input_data[fuel_column] = 1

    # Car Name One-Hot Encoding
    car_column = f"Car_Name_{car_name}"

    if car_column in input_data.columns:
        input_data[car_column] = 1
    else:
        st.error("Selected car name was not found in training features.")
        st.stop()

    # Model Prediction
    prediction = model.predict(input_data)[0]

    # Display Result
    st.success("Prediction Completed!")

    st.subheader("Estimated Selling Price")

    st.markdown(
        f"## ₹ {prediction:.2f} Lakhs"
    )

    st.info(
        "This is an estimated price. "
        "Actual selling price may vary."
    )
