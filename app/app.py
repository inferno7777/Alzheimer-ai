import streamlit as st
import pandas as pd
import tempfile
import os

from app.inference import predict
from utils.logger import save_prediction, init_csv

# page config
st.set_page_config(page_title="Alzheimer AI", layout="centered")

st.title("🧠 Alzheimer MRI Detection AI")
st.write("Upload MRI image and get prediction")

# init csv
init_csv()

# upload image
uploaded = st.file_uploader("Upload MRI Image", type=["jpg", "jpeg", "png"])

if uploaded:

    # show image
    st.image(uploaded, caption="Uploaded MRI", use_container_width=True)

    # safe temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded.getbuffer())
        temp_path = tmp.name

    # prediction
    label, confidence, probs = predict(temp_path)

    # output
    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {confidence:.2f}%")

    # result message
    if label == "NonDemented":
        st.success("Normal Brain 🧠")
    else:
        st.warning("Signs of Alzheimer detected ⚠️")

    # probability chart
    st.bar_chart(probs)

    # save to CSV
    save_prediction(uploaded.name, label, confidence)

    st.success("Saved to prediction.csv ✔")

# show history
st.markdown("---")

if st.checkbox("Show Prediction History"):
    try:
        df = pd.read_csv("outputs/prediction.csv")
        st.dataframe(df)
    except:
        st.warning("No prediction history found yet")