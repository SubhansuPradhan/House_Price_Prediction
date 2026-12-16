from altair.theme import options
from scipy._lib._util import float_factorial
from altair import Longitude
import streamlit as st 
import pandas as pd 
import joblib 
import os

st.set_page_config(
    page_title = "House Price Prediction",
    page_icon = "🏡",
    layout = "wide"
)

if not os.path.exists("Model/best_model.pkl"):
    st.error("Model not found. First run: Python train.py")
    st.stop()

model = joblib.load("Model/best_model.pkl")
info = joblib.load("Model/model_info.pkl")

df = pd.read_csv("data/housing.csv")

st.title("🏡 House Price Prediction")

st.write(
    "Enter Housing and Location Details to Get You House Price"
    "The Median House Value"
)

st.info(f"Selected Machine Learning Model: {info['best_moel_name']}")

st.divider()

st.subheader("Enter Housing Deatils")

col1, col2 = st.columns(2)

with col1:

    longitude = st.number_input(
        "Longitude",
        min_value=float(df["longitude"].min()),
        max_value=float(df["longitude"].max()),
        value = -119.0
    )

    latitude = st.number_input(
        "Latitude",
        min_value=float(df["latitude"].min()),
        max_value=float(df["latitude"].max()),
        value = 36.0
    )

    housing_median_age = st.number_input(
        "Housing Median Age",
        min_value=0.0, 
        max_value=float(df["housing_median_age"].max()),
        value=20.0
    )

    total_rooms = st.number_input(
        "Total Rooms",
        min_value=1.0,
        max_value=float(df["total_rooms"].max()),
        value=200.0
    )

    total_bedrooms = st.number_input(
        "Total Bedrooms",
        min_value=1.0,
        max_value=float(df["total_bedrooms"].max()),
        value=20.0
    )


with col2:

    population = st.number_input(
        "Population",
        min_value=1.0,
        max_value=float(df["population"].max()),
        value=1000.0
    )

    households = st.number_input(
        "HouseHolds", 
        min_value=10.0,
        max_value=float(df["households"].max()),
        value=350.0
    )
    
    median_income = st.number_input(
        "Median Income", 
        min_value=float(df["median_income"].min()),
        max_value=float(df["median_income"].max()),
        value=4.0
    )

    ocean_proximity = st.selectbox(
        "Ocean Proximity",
        options = sorted(df["ocean_proximity"].dropna().unique())
    )
    
input_data = pd.DataFrame([{
    "longitude": longitude,
    "latitude": latitude,
    "housing_median_age": housing_median_age,
    "total_rooms": total_rooms,
    "total_bedrooms": total_bedrooms,
    "population": population,
    "households": households,
    "median_income": median_income,
    "ocean_proximity": ocean_proximity
}])   

st.divider()

if st.button("Predict House Value", type="primary"):
    prediction = model.predict(input_data)[0]
    
    st.success("Prediction Completed!")

    st.metric(
        label="Estimated Median House Price",
        value= f"${prediction:,.2f}"
    )

    st.caption(
        "This is a model estimate based on the historical data"
    )

    st.badge("California Housing Dataset")

st.divider()

st.subheader("Model Performance Comparison")

results = info["results"]

st.dataframe(
    results,
    use_container_width=True,
    hide_index=True
)

st.bar_chart(
    results.set_index("Model")["RMSE"]
)

st.subheader("Dataset Preview")
st.dataframe(df, use_container_width=True)
    
