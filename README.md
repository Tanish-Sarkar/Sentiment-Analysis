
# Sentiment Analysis – Classic NLP Pipeline

## 🚀 Project Overview
This project implements a **classic NLP-based sentiment analysis system** using the **IMDB Movie Reviews dataset**.  
It demonstrates a full **text-processing → feature extraction → model training → API deployment** pipeline **without transformers**, focusing on strong NLP fundamentals.

The system classifies movie reviews as **positive** or **negative** and exposes a **FastAPI inference endpoint** for real-time predictions.

---

## 🎯 Objectives
- Build a complete **classical NLP pipeline**
- Perform text cleaning, tokenization, stopword removal, and stemming
- Use **TF-IDF** for feature extraction
- Train a **Logistic Regression** classifier
- Evaluate using **Accuracy, F1-score, Confusion Matrix**
- Serve predictions via a **FastAPI REST API**

---

## 🧠 Approach

### Text Preprocessing
- Lowercasing
- HTML tag removal
- URL removal
- Punctuation & digit removal
- Stopword removal (NLTK)
- Stemming (Porter Stemmer)

### Feature Extraction
- TF-IDF Vectorization
- Unigrams + Bigrams
- Max features capped for efficiency

### Model
- Logistic Regression
- Optimized for binary classification
- Probability-based confidence output

---

## 📂 Project Structure

```

project-sentiment/
│
├── data/
│   ├── imdb.csv
│   └── imdb_clean.csv
│
├── models/
│   ├── sentiment_model.joblib
│   └── vectorizer.joblib
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
└── README.md

````

---

## 📦 Installation

### 1️⃣ Create virtual environment
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
````

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🏋️ Training the Model

Ensure `data/imdb_clean.csv` exists.

Run:

```bash
python -m src.train
```

This will:

* Train the model
* Evaluate performance
* Save:

  * `models/sentiment_model.joblib`
  * `models/vectorizer.joblib`

---

## 📊 Evaluation Metrics (Sample)

```
Accuracy: 0.89+
F1 Score: 0.89+
Confusion Matrix:
[[TN FP]
 [FN TP]]
```

(Exact values may vary slightly due to randomness.)

---

## ⚡ API Inference

### Start the FastAPI server

```bash
uvicorn src.predict:app --reload
```

Open Swagger UI:

```
http://127.0.0.1:8000/docs
```

---

### Example CURL Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
-H "Content-Type: application/json" \
-d "{\"text\": \"This movie was absolutely fantastic\"}"
```

### Example Response

```json
{
  "sentiment": "positive",
  "confidence": 0.97
}
```

---

## 🧪 Example Predictions

| Review                         | Prediction |
| ------------------------------ | ---------- |
| "Amazing acting and storyline" | Positive   |
| "Boring movie, waste of time"  | Negative   |

---

## 🧰 Tech Stack

* Python
* NLTK
* scikit-learn
* FastAPI
* Uvicorn
* Pandas / NumPy

---

## 🧠 Learning Outcomes

* Built a **production-ready NLP pipeline**
* Understood **classical NLP vs Transformer workflows**
* Learned **model artifact handling**
* Deployed ML inference via REST API

---

## 🔮 Future Improvements

* Compare with Word2Vec / GloVe embeddings
* Replace Logistic Regression with LightGBM
* Add Streamlit UI
* Upgrade to Transformer-based model

---

## 👤 Author

**Tanish Sarkar**
Pre-Transformer NLP Projects

