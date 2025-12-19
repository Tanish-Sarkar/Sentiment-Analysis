from pathlib import Path
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

from src.preprocess import load_vectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.joblib"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizer.joblib"

print(BASE_DIR)
print(MODEL_PATH)
print(VECTORIZER_PATH)

class ReviewRequest(BaseModel):
    text: str

app = FastAPI(title="Sentiment Analysis API")

model = joblib.load(MODEL_PATH)
vectorizer = load_vectorizer(VECTORIZER_PATH)

@app.post("/predict")
def predict_sentiment(request: ReviewRequest):
    text_vec = vectorizer.transform([request.text])
    pred = model.predict(text_vec)[0]
    prob = model.predict_proba(text_vec)[0].max()

    return {
        "sentiment": "positive" if pred == 1 else "negative",
        "confidence": float(prob)
    }
