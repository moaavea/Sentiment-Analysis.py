import streamlit as st
import pandas as pd
from transformers import pipeline

# 🌟 Page setup
st.set_page_config(page_title="Sentiment Analysis", layout="centered")

# 🎨 Custom Title (Green)
st.markdown(
    """
    <div style='text-align: center;'>
        <h1 style='color:green;'>📊 Customer Review Sentiment Analysis (DistilBERT)</h1>
        <h3 style='color:gray;'>Single & Bulk Review Analysis with Transformers </h3>
        <p style='font-size:16px; color:#555;'>Using <b>DistilBERT</b> from Hugging Face Hub for accurate results 🚀</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write()

# ✅ Load model directly from Hugging Face Hub
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

# CSV Upload Option 
st.subheader("📂 Step 1: Bulk Review Analysis (Upload CSV)")
uploaded_file = st.file_uploader("Upload a CSV file with a column named 'review'", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    if "review" in df.columns:
        results = sentiment_pipeline(df["review"].tolist())

        st.subheader("📊 Results from CSV")
        for review, result in zip(df["review"], results):
            label = result["label"]
            score = result["score"]
            st.write(f"**Review:** {review}")
            st.write(f"➡ Sentiment: {label} (Confidence: {score:.2f})")
            st.write("---")

        # 📌 Summary Section
        positive = sum(1 for r in results if r["label"] == "POSITIVE")
        negative = sum(1 for r in results if r["label"] == "NEGATIVE")

        st.subheader("📌 Summary (CSV)")
        st.write(f"✅ Positive Reviews: {positive}")
        st.write(f"❌ Negative Reviews: {negative}")
    else:
        st.error("⚠️ CSV must contain a 'review' column.")

st.write()

# Single Review Option 
st.subheader("📝 Step 2: Single Review Analysis")
review_text = st.text_area("💬 Enter your review here:")

if st.button("✨ Analyze Single Review"):
    if review_text.strip():
        result = sentiment_pipeline(review_text)[0]
        label = result["label"]
        score = result["score"]

        st.subheader("Result")
        st.write(f"**Review:** {review_text}")
        st.write(f"➡ Sentiment: {label} (Confidence: {score:.2f})")
