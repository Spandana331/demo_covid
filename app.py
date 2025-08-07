import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image


st.title("COVID-19, Normal, Pneumonia Image Classifier")

@st.cache_resource
def load_covid_model():
    model = load_model("C://Users//Bayyapu spandana//OneDrive//문서//DEMO-COVID//Data//covid_pneu_model.h5")
    return model

model = load_covid_model()


class_names = ["Covid19", "Normal", "Pneumonia"]


uploaded_file = st.file_uploader("Upload a chest X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    
    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)

    
    img = Image.open(uploaded_file).convert('RGB')
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    
    prediction = model.predict(img_array)
    
    
    if prediction.shape[1] == 3:
        predicted_index = np.argmax(prediction[0])
        confidence = prediction[0][predicted_index]
        st.success(f"Prediction: **{class_names[predicted_index]}** ({confidence*100:.2f}% confidence)")
    
    elif prediction.shape[1] == 1:
        predicted_index = int(prediction[0][0] > 0.5)
        confidence = prediction[0][0] if predicted_index == 1 else 1 - prediction[0][0]
        st.success(f"Prediction: **{class_names[predicted_index]}** ({confidence*100:.2f}% confidence)")
    else:
        st.error("Unexpected prediction output shape.")
