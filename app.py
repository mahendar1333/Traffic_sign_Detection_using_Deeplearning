import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# Load model
model = tf.keras.models.load_model("model/traffic_sign_model.h5")

# Labels
from src.labels import labels

# Load metrics
metrics_df = pd.read_csv("epoch_metrics.csv")
cm_df = pd.read_csv("confusion_matrix_values.csv", index_col=0)

st.set_page_config(page_title="Traffic Sign Detector", page_icon="🚦", layout="wide")

# Sidebar UI
st.sidebar.title("🚦 Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "📊 Training Report", "📉 Confusion Matrix", "🔍 Predict Image"])

st.sidebar.markdown("---")
st.sidebar.write("Made by **Vishnu Vardhan** ")

# HOME PAGE
if page == "🏠 Home":
    st.title("🚦 Traffic Sign Detection Dashboard")
    st.write("Deep Learning | TensorFlow 2.20 | Streamlit")

    st.image("training_plots.png", caption="Training Accuracy & Loss")

    st.success("Use the sidebar to explore Training Reports, Confusion Matrix, and Prediction Tool.")

# TRAINING REPORT
elif page == "📊 Training Report":
    st.title("📊 Training Accuracy & Loss Per Epoch")

    st.write("### 📌 Epoch Metrics Table")
    st.dataframe(metrics_df.style.highlight_max(axis=0))

    # Accuracy plot
    st.write("### 📉 Training vs Validation Accuracy")
    fig1, ax1 = plt.subplots(figsize=(8,4))
    ax1.plot(metrics_df["epoch"], metrics_df["train_accuracy"], label="Train Accuracy")
    ax1.plot(metrics_df["epoch"], metrics_df["val_accuracy"], label="Val Accuracy")
    ax1.legend()
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    st.pyplot(fig1)

    # Loss plot
    st.write("### 📉 Training vs Validation Loss")
    fig2, ax2 = plt.subplots(figsize=(8,4))
    ax2.plot(metrics_df["epoch"], metrics_df["train_loss"], label="Train Loss")
    ax2.plot(metrics_df["epoch"], metrics_df["val_loss"], label="Val Loss")
    ax2.legend()
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    st.pyplot(fig2)

# CONFUSION MATRIX PAGE
elif page == "📉 Confusion Matrix":
    st.title("📉 Confusion Matrix Results")

    st.write("### 🔎 Heatmap")
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", ax=ax)
    st.pyplot(fig)

    st.write("### 📉 Per-Class Prediction Summary")
    st.dataframe(cm_df)

# PREDICTION PAGE
elif page == "🔍 Predict Image":
    st.title("🔍 Upload Image for Prediction")

    uploaded_file = st.file_uploader("Upload Traffic Sign Image", type=["jpg","jpeg","png"])

    if uploaded_file:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, width=300, caption="Uploaded Image")

        # preprocess image
        img_resized = img.resize((128,128))
        img_array = np.array(img_resized)/255.0
        img_array = np.expand_dims(img_array, 0)

        preds = model.predict(img_array)[0]

        # predicted class
        pred_idx = np.argmax(preds)
        pred_label = labels[pred_idx]

        st.success(f"### 🚦 Prediction: **{pred_label}**")

        # Probability Bars
        st.write("### 📊 Prediction Probabilities")
        prob_df = pd.DataFrame({
            "Label": list(labels.values()),
            "Probability": preds
        })
        st.bar_chart(prob_df.set_index("Label"))
