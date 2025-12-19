import re
import joblib
import string

from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

import nltk 
nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))
STEMMER = PorterStemmer()

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)  # remove HTML
    text = re.sub(r"http\S+", "", text)  # remove URLs
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)

    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS]
    tokens = [STEMMER.stem(t) for t in tokens]

    return " ".join(tokens)


def build_vectorizer(max_features: int = 10000):
    return TfidfVectorizer(
        preprocessor=clean_text,
        max_features=max_features,
        ngram_range=(1,2)
    )

def save_vectorizer(vectorizer, path: str):
    joblib.dump(vectorizer, path)

def load_vectorizer(path: str):
    return joblib.load(path)