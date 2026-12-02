"""
Reference Scikit-Learn + FastAPI adapter for external datasets (e.g., Kaggle/ISOT CSV).
Run `python3 ml_service/train.py` for the built-in zero-dependency TF-IDF + Logistic Regression model,
or install `ml_service/requirements.txt` and run this script against your own labeled CSV dataset.
"""

import os
import re
from typing import Optional

try:
    import joblib
    import pandas as pd
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
except ImportError as exc:
    raise SystemExit(
        "FastAPI / scikit-learn packages are not installed. "
        "Use `python3 ml_service/server.py` for the built-in Python ML service, "
        "or install requirements via `pip install -r ml_service/requirements.txt`."
    ) from exc


def clean_article_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def train_from_csv(csv_path: str, output_dir: str = "ml_service/artifacts") -> None:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text", "label"])
    df["clean_text"] = df["text"].astype(str).apply(clean_article_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(X_train_tfidf, y_train)

    acc = accuracy_score(y_test, model.predict(X_test_tfidf))
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(output_dir, "sklearn_vectorizer.pkl"))
    joblib.dump(model, os.path.join(output_dir, "sklearn_model.pkl"))
    print(f"Trained scikit-learn model saved to {output_dir} (holdout accuracy: {acc:.4f})")


app = FastAPI(title="TruthLens ML API")


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=15, max_length=15000)


@app.post("/predict")
def predict(req: AnalyzeRequest):
    vec_path = "ml_service/artifacts/sklearn_vectorizer.pkl"
    clf_path = "ml_service/artifacts/sklearn_model.pkl"
    if not (os.path.exists(vec_path) and os.path.exists(clf_path)):
        raise HTTPException(status_code=503, detail="Scikit-learn artifacts not found. Train model first.")

    vectorizer = joblib.load(vec_path)
    model = joblib.load(clf_path)
    cleaned = clean_article_text(req.text)
    features = vectorizer.transform([cleaned])
    probs = model.predict_proba(features)[0]
    classes = list(model.classes_)
    pred_idx = int(probs.argmax())
    return {
        "prediction": str(classes[pred_idx]).upper(),
        "confidence": round(float(probs[pred_idx]) * 100.0, 2),
    }
