# src/stage1_inference.py

import joblib
import lightgbm as lgb
import numpy as np

MODEL_PREFIX = "models/stage1_binary"

tfidf = joblib.load(f"{MODEL_PREFIX}_tfidf.pkl")
model = lgb.Booster(model_file=f"{MODEL_PREFIX}_lgb.txt")


def predict_stage1(text):
    X = tfidf.transform([text])

    # LightGBM binary returns probability of class 1
    prob_malicious = model.predict(X)[0]

    if prob_malicious >= 0.5:
        label = 1   # Malicious
        conf = float(prob_malicious)
    else:
        label = 0   # Normal
        conf = float(1 - prob_malicious)

    return label, conf