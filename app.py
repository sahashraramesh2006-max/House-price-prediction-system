import streamlit as st
import joblib
import numpy as np

st.title("House Price Prediction System")
st.write("Enter property details to predict price:")

model = joblib.load('house_price_model.pkl')

area = st.slider("Area (sqft)", 600, 3500, 1800)
bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5])
bathrooms = st.selectbox("Bathrooms", [1, 2, 3])
age = st.slider("Age of House (years)", 0, 30, 5)
location = st.slider("Location Score (5=Average, 10=Premium)", 5, 10, 8)

if st.button("Predict Price"):
    price = model.predict([[area, bedrooms, bathrooms, age, location]])[0]
    st.success(f"Estimated Price: Rs {price:,.0f}")
