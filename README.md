![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NLP](https://img.shields.io/badge/NLP-Classic-green)
![Scikit--Learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-teal)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
![Status](https://img.shields.io/badge/Status-Production--Ready-brightgreen)

#

# 🎬 Sentiment Analysis – Classic NLP Pipeline

A **production-ready sentiment analysis system** built using **classical NLP techniques** on the IMDB Movie Reviews dataset.  
This project demonstrates an **end-to-end NLP workflow** — from raw text preprocessing to model training, evaluation, and real-time inference via API and UI.

> ⚠️ No transformers were used.  
> This project intentionally focuses on **strong NLP fundamentals** before moving to modern LLM-based systems.

---

## UI LOOK
<img src="https://github.com/Tanish-Sarkar/Sentiment-Analysis/blob/main/outputs/Streamlit%20UI.png" alt="img" width="800px">
---

## 🚀 Project Overview

The system classifies movie reviews as **Positive** or **Negative** using a **TF-IDF + Logistic Regression** pipeline and exposes predictions through:

- ✅ A **FastAPI REST API**
- ✅ An **Streamlit interactive UI**

This project is part of my **Pre-Transformer NLP Project Series**, designed to build deep intuition for text pipelines and production ML systems.

---

## 🎯 Objectives

- Build a **classical NLP pipeline** from scratch
- Perform robust **text preprocessing**
- Extract features using **TF-IDF**
- Train and evaluate a **machine-learning classifier**
- Persist and reload model artifacts safely
- Serve predictions via a **REST API**
- (Optional) Provide a **human-friendly UI**

---

## 🧠 System Design & Approach

### 🔹 Text Preprocessing
- Lowercasing
- HTML tag removal
- URL removal
- Punctuation & digit removal
- Stopword removal (NLTK)
- Stemming (Porter Stemmer)

### 🔹 Feature Extraction
- TF-IDF Vectorization
- Unigrams + Bigrams
- Feature cap for efficiency & generalization

### 🔹 Model
- Logistic Regression (binary classification)
- Probability-based confidence scores
- Lightweight, fast, and interpretable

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
├── app.py              # Streamlit UI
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

```bash
python -m src.train
```

This will:

* Train the sentiment classifier
* Evaluate performance
* Save model artifacts:

  * `models/sentiment_model.joblib`
  * `models/vectorizer.joblib`

---

## 📊 Evaluation Metrics (Sample)

```
Accuracy: ~0.89
F1 Score: ~0.89
Confusion Matrix:
[[TN FP]
 [FN TP]]
```

*(Exact values may vary slightly due to randomness.)*

---

## ⚡ API Inference (FastAPI)

### Start the server

```bash
uvicorn src.predict:app --reload
```

Open Swagger UI:

```
http://127.0.0.1:8000/docs
```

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

<h3>Example String</h3>
<img src="https://github.com/Tanish-Sarkar/Sentiment-Analysis/blob/main/outputs/string.png" alt='img' width="800px"/>  
#
<h3>Example Strin Outputg</h3>
<img src="https://github.com/Tanish-Sarkar/Sentiment-Analysis/blob/main/outputs/prediction.png" alt='img' width="800px"/>  
---

## 🖥️ Interactive UI (Streamlit)

Run:

```bash
streamlit run app.py
```

Provides a simple UI to test predictions interactively.

---

## 🧪 Example Predictions

| Review                       | Prediction |
| ---------------------------- | ---------- |
| Amazing acting and storyline | Positive   |
| Boring movie, waste of time  | Negative   |

---

## 🧰 Tech Stack

* Python
* NLTK
* scikit-learn
* FastAPI
* Uvicorn
* Streamlit
* Pandas / NumPy

---

## 🧠 Learning Outcomes

* Built a **production-style NLP system**
* Understood **classical NLP pipelines end-to-end**
* Learned **artifact management & safe loading**
* Deployed ML inference via **REST API**
* Created a **user-facing ML demo UI**

---

## 🔮 Future Improvements

* Compare TF-IDF vs Word2Vec / GloVe
* Replace Logistic Regression with LightGBM
* Add batch inference & logging
* Upgrade to Transformer-based model
* Deploy to cloud (Render / Hugging Face Spaces)

---

## 👤 Author

**Tanish Sarkar**
Pre-Transformer NLP Projects
