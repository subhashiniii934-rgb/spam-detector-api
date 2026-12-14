from fastapi import FastAPI
import pickle, re
import numpy as np
from tensorflow.keras.models import load_model

app = FastAPI(title="Spam SMS Detector API")

model = load_model("spam_detector_model.h5")
with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

@app.get("/")
def home():
    return {"message": "Spam Detector API is Running"}

@app.post("/predict")
def predict(data: dict):
    msg = data.get("message", "")
    clean = clean_text(msg)
    vec = vectorizer.transform([clean]).toarray()
    proba = float(model.predict(vec, verbose=0)[0][0])
    label = "spam" if proba > 0.5 else "ham"
    return {
        "message": msg,
        "prediction": label,
        "spam_probability": round(proba, 4),
        "ham_probability": round(1-proba, 4)
    }
