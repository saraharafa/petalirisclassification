import streamlit as st
import joblib
import pandas as pd
import numpy as np

# 1. Load the saved models
try:
    data = joblib.load('my_iris_models.pkl')
    clf = data['decision_tree']
    gnb = data['naive_bayes']
    class_names = data['class_names']
    feature_names = data['feature_names']
except FileNotFoundError:
    st.error("Please run 'train_and_save.py' first to generate the model file!")
    st.stop()

st.title("Iris Classification App")
st.write("Based on your custom Decision Tree and Naive Bayes models.")

# 2. Sidebar: Select Model
model_choice = st.radio("Select Model:", ["Decision Tree", "Naive Bayes"])
active_model = clf if model_choice == "Decision Tree" else gnb

# 3. Inputs: Dynamic Sliders for the 4 Features
st.subheader("Input Features")
input_data = []

# Create a slider for each feature (Sepal Length, Width, etc.)
for feature in feature_names:
    val = st.slider(f"{feature.capitalize()}", 0.0, 10.0, 5.0)
    input_data.append(val)

# Convert list to 2D array for prediction
input_array = np.array([input_data])

# 4. Predict
if st.button("Classify Flower"):
    prediction_idx = active_model.predict(input_array)[0]
    prediction_name = class_names[prediction_idx]
    
    st.success(f"Prediction: **{prediction_name.upper()}**")
    
    # Optional: Show probabilities if the model supports it
    if hasattr(active_model, "predict_proba"):
        probs = active_model.predict_proba(input_array)
        st.write("Confidence Scores:")
        st.bar_chart(pd.DataFrame(probs.T, index=class_names, columns=["Probability"]))
