import streamlit as st
import joblib as jb
import numpy as np
import sys
import os

st.set_page_config(page_title="Hello Streamlit", page_icon=":wave:")

st.title("Flower Classification App")
st.image("https://images.pexels.com/photos/298246/pexels-photo-298246.jpeg?cs=srgb&dl=nature-field-flowers-298246.jpg&fm=jpg", caption="Flower Image", use_container_width=True)

# Try to load model and label encoder; show error message if missing
model = None
le = None

try:
    if os.path.exists("model.pkl"):
        model = jb.load("model.pkl")
    if os.path.exists("labelEncoder.pkl"):
        le = jb.load("labelEncoder.pkl")
except Exception as e:
    st.error(f"Error loading model files: {e}")

if model is None or le is None:
    st.warning("⚠️ Model files (model.pkl, labelEncoder.pkl) not found. Please ensure they are in the working directory.")
else:
    sepal_length = st.number_input("Enter Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.0)
    sepal_width = st.number_input("Enter Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5)
    petal_length = st.number_input("Enter Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.5)
    petal_width = st.number_input("Enter Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2)   
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    if st.button("Predict Flower Species"):
        prediction_num = model.predict(input_data)
        predicted_class = le.inverse_transform(prediction_num)[0]
        st.success(f"The predicted flower species is: {predicted_class}")