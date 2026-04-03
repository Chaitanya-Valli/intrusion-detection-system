import gdown
import os

# Download model if not exists
if not os.path.exists("model.pkl"):
    url = "https://drive.google.com/uc?id=1R_p_3OZfN8g0SvodE_Et19DDRySpmYR9"
    gdown.download(url, "model.pkl", quiet=False)
import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Page config
st.set_page_config(page_title="SentinelNet IDS", layout="wide")

# Load model
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# ----------- DARK STYLE -----------
st.markdown("""
    <style>
    body {
        background-color: #0E1117;
        color: white;
    }
    .stApp {
        background-color: #0E1117;
    }
    </style>
""", unsafe_allow_html=True)

# ----------- TITLE -----------
st.markdown("<h1 style='text-align:center; color:#00FFD1;'>🚀 SentinelNet IDS</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align:center;'>AI-Powered Intrusion Detection System</h4>", unsafe_allow_html=True)

st.write("---")

# ----------- INPUT -----------
st.subheader("🔢 Enter Network Features")

col1, col2 = st.columns(2)

with col1:
    f1 = st.number_input("Feature 1")
    f2 = st.number_input("Feature 2")
    f3 = st.number_input("Feature 3")

with col2:
    f4 = st.number_input("Feature 4")
    f5 = st.number_input("Feature 5")

# ----------- BUTTON -----------
if st.button("🚀 Run Detection"):

    features = np.array([f1, f2, f3, f4, f5]).reshape(1, -1)
    features = scaler.transform(features)

    prediction = model.predict(features)[0]

    # ----------- ALERT -----------
    if prediction == 1:
        st.error("🚨 ALERT: Intrusion Detected!")
    else:
        st.success("✅ Normal Traffic")

    # ----------- METRICS -----------
    st.write("---")

    col1, col2, col3 = st.columns(3)

    total = 1
    attack = int(prediction)
    percent = attack * 100

    col1.metric("📊 Total Traffic", total)
    col2.metric("⚠️ Attacks", attack)
    col3.metric("📈 Attack %", f"{percent}%")

    # ----------- GRAPH -----------
    st.write("### 📊 Attack Distribution")

    fig, ax = plt.subplots()
    ax.bar(['Normal', 'Attack'], [1 - prediction, prediction])
    st.pyplot(fig)

    # ----------- CONFUSION MATRIX -----------
    st.write("### 📉 Confusion Matrix")

    y_true = [0, 1]
    y_pred = [0, prediction]

    cm = confusion_matrix(y_true, y_pred)

    fig2, ax2 = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax2)

    st.pyplot(fig2)