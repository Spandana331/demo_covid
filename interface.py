import streamlit as st
import numpy as np
import requests
import joblib
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import google.generativeai as genai


genai.configure(api_key="AIzaSyDQC00nVWYIh3GN9vEklXwkunXFeKc6cps")


ml = load_model("C:\\Users\\Bayyapu spandana\\OneDrive\\문서\\DEMO-COVID\\Data\\covid_pneu_model.h5")
classs = ["Covid19", "Normal", "Pneumonia"]

st.title("⚕️Pneumonia / Covid Diagnosis System 🫁")


upl = st.file_uploader("Upload a chest X-ray image", type=["png", "jpg", "jpeg"])

if upl:
    img = Image.open(upl).convert("RGB")
    img = img.resize((224, 224))
    st.image(img, use_column_width=True)
    img_array = image.img_to_array(img)
    input_img = np.expand_dims(img_array, axis=0) / 255.0

    
    prd = ml.predict(input_img)
    res = np.argmax(prd)
    clss = classs[res]
    st.write(f"🩺 Predicted: **{clss}**")

    if clss == "Normal":
        st.success("✅ You are healthy")
    else:
        st.subheader("🚨 Further Diagnosis Required")
        
      
        Age = st.slider("Age", 0, 80)
        Gn = st.selectbox("Gender", ["Male", "Female"])
        fv = st.selectbox("Fever", ["Yes", "No"])
        cf = st.selectbox("Cough", ["Yes", "No"])
        ft = st.selectbox("Fatigue", ["Yes", "No"])
        brt = st.selectbox("Breathlessness", ["Yes", "No"])
        cm = st.selectbox("Comorbidity", ["Yes", "No"])
        stage = st.selectbox("Stage", ["mild", "moderate", "severe"])
        tp = st.selectbox("Type", ["viral", "moderate", "severe"])
        ts = st.slider("Tumor Size", 0, 5)

       
        gn_num = 1 if Gn == "Male" else 0
        fv_num = 1 if fv == "Yes" else 0
        cf_num = 1 if cf == "Yes" else 0
        ft_num = 1 if ft == "Yes" else 0
        brt_num = 1 if brt == "Yes" else 0
        cm_num = 1 if cm == "Yes" else 0
        stage_num = 0 if stage == "mild" else 1 if stage == "moderate" else 2
        tp_num = 0 if tp == "viral" else 1 if tp == "moderate" else 2

       
        data_inp = {
            "Age": Age,
            "Gender": gn_num,
            "Fever": fv_num,
            "Cough": cf_num,
            "Fatigue": ft_num,
            "Breathlessness": brt_num,
            "Comorbidity": cm_num,
            "Stage": stage_num,
            "Type": tp_num,
            "Tumor_Size": ts
        }

        
        if st.button("Predict"):
            try:
                res = requests.post("http://127.0.0.1:8000/predict", json=data_inp)
                response = res.json()
                prediction = response["Prediction"]
                st.write(f"🔮 Risk Score: **{prediction}**")

                if prediction > 0.5:
                    prompt = "Suggest a lifestyle habit to overcome pneumonia or covid or general respiratory illness"
                    chat = genai.ChatModel(model="gemini-pro")
                    suggestion = chat.send_message(prompt)
                    st.subheader("🏃‍♀️ Lifestyle Suggestion")
                    st.markdown(suggestion.text)
            except Exception as e:
                st.error(f"Prediction failed: {e}")


                st.subheader("🗣️ Share Your Feedback")

# Rating from 1 to 5
feedback_score = st.slider("How satisfied are you with this diagnosis?", 1, 5)

# Optional comment
feedback_comment = st.text_area("Any additional feedback or suggestions?")

# Submit feedback button
if st.button("Submit Feedback"):
    st.success("🙏 Thank you for your feedback!")

    # Display summary (optional)
    st.write("**Your Rating:**", feedback_score)
    if feedback_comment:
        st.write("**Your Comment:**", feedback_comment)

    # Optional: Save feedback to file (uncomment to use)
    # import pandas as pd
    # feedback_df = pd.DataFrame([{
    #     "Rating": feedback_score,
    #     "Comment": feedback_comment
    # }])
    # feedback_df.to_csv("user_feedback.csv", mode="a", header=False, index=False)