import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from preprocess import save_vectorizer, build_vectorizer

DATA_PATH = "data/imdb_clean.csv"
VECTORIZER_PATH = "models/vectorizer.joblib"
MODEL_PATH = "models/sentiment_model.joblib"


def train():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    X = df["review"].values
    y = df["sentiment"].values  # 0 = negative, 1 = positive

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Building TF-IDF vectorizer...")
    vectorizer = build_vectorizer
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.fit_transform(X_test)

    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    print("Evaluating...")
    y_pred = model.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    print("Saving model and vectorizer...")
    save_vectorizer(vectorizer, VECTORIZER_PATH)
    joblib.dump(model, MODEL_PATH)

    print("Training complete.")


if "__name__" == "__main__":
    train()
