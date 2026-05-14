# src/stage1_model.py

import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

DATA_PATH = "data/processed/combined_binary.csv"


# ==========================================================
# TRAIN STAGE-1 (Binary: 0=Benign, 1=Malicious)
# ==========================================================
def train_stage1(save_path_prefix="models/stage1_binary"):

    print("[Stage-1] Loading binary dataset...")
    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)

    texts = df["text"].tolist()
    labels = df["label"].tolist()

    print(f"[Stage-1] Total samples: {len(texts)}")

    # Split
    X_train_texts, X_val_texts, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    # TF-IDF
    print("[Stage-1] Vectorizing with TF-IDF...")
    tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 6),
        max_features=12000,
        min_df=2
    )

    X_train = tfidf.fit_transform(X_train_texts)
    X_val = tfidf.transform(X_val_texts)

    # LightGBM Binary
    print("[Stage-1] Training LightGBM (binary)...")
    model = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=0.05,
        num_leaves=63,
        max_depth=7,
        n_estimators=500,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        verbose=-1
    )

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_val)

    print("\n[Stage-1 Binary Performance]")
    print(classification_report(y_val, y_pred, digits=4))

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(tfidf, f"{save_path_prefix}_tfidf.pkl")
    model.booster_.save_model(f"{save_path_prefix}_lgb.txt")

    print("\n[Stage-1] Model saved successfully.")

    return tfidf, model


# ==========================================================
# LOAD MODEL
# ==========================================================
def load_stage1(prefix="models/stage1_binary"):

    tfidf = joblib.load(f"{prefix}_tfidf.pkl")
    booster = lgb.Booster(model_file=f"{prefix}_lgb.txt")

    return tfidf, booster


# ==========================================================
# PREDICT
# ==========================================================
def predict_stage1(tfidf, model, text):

    X = tfidf.transform([text])
    prob = model.predict(X)[0]   # probability of malicious

    label = 1 if prob >= 0.5 else 0
    return label, float(prob)


# ==========================================================
if __name__ == "__main__":
    train_stage1()