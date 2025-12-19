import streamlit as st
import joblib
from pathlib import Path

from src.preprocess import load_vectorizer

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.joblib"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizer.joblib"

# ---------- Load artifacts ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = load_vectorizer(VECTORIZER_PATH)
    return model, vectorizer

model, vectorizer = load_artifacts()

# ---------- UI ----------
st.set_page_config(page_title="Sentiment Analysis", page_icon="🎬")

st.title("🎬 Movie Review Sentiment Analysis")
st.write("Enter a movie review and get sentiment prediction.")

review_text = st.text_area(
    "Movie Review",
    placeholder="Type your movie review here...",
    height=150
)

if st.button("Predict Sentiment"):
    if review_text.strip() == "":
        st.warning("Please enter a review.")
    else:
        review_vec = vectorizer.transform([review_text])
        pred = model.predict(review_vec)[0]
        prob = model.predict_proba(review_vec)[0].max()

        sentiment = "Positive 😊" if pred == 1 else "Negative 😞"

        st.subheader("Prediction")
        st.success(f"Sentiment: **{sentiment}**")
        st.info(f"Confidence: **{prob:.2f}**")
