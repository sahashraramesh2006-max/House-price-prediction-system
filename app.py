import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

st.title("House Price Prediction System")
st.write("Enter property details to predict price:")

# Train model inside app - no .pkl needed
np.random.seed(42)
n = 1000
df = pd.DataFrame({
    'Area_sqft': np.random.randint(600, 3500, n),
    'Bedrooms': np.random.randint(1, 6, n),
    'Bathrooms': np.random.randint(1, 4, n),
    'Age_years': np.random.randint(0, 30, n),
    'Location_Score': np.random.randint(5, 11, n)
})
df['Price'] = (800000 + df['Area_sqft']*4200 + df['Bedrooms']*350000
               + df['Bathrooms']*200000 - df['Age_years']*25000
               + df['Location_Score']*400000 + np.random.normal(0, 450000, n))

X = df[['Area_sqft','Bedrooms','Bathrooms','Age_years','Location_Score']]
y = df['Price']
model = LinearRegression()
model.fit(X, y)

area = st.slider("Area (sqft)", 600, 3500, 1800)
bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5])
bathrooms = st.selectbox("Bathrooms", [1, 2, 3])
age = st.slider("Age of House (years)", 0, 30, 5)
location = st.slider("Location Score (5=Average, 10=Premium)", 5, 10, 8)

if st.button("Predict Price"):
    price = model.predict([[area, bedrooms, bathrooms, age, location]])[0]
    st.success(f"Estimated Price: Rs {price:,.0f}")
