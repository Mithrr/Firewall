# src/build_stage2_dataset.py

import pandas as pd
import os

INPUT_PATH = "data/processed/combined_multiclass.csv"
OUTPUT_PATH = "data/processed/stage2_dataset.csv"

def build_stage2():

    df = pd.read_csv(INPUT_PATH)

    # Keep only SQLi (1) and XSS (2)
    df = df[df["label"].isin([1, 2])]

    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)

    # Re-map labels:
    # SQLi -> 0
    # XSS  -> 1
    df["label"] = df["label"].map({1: 0, 2: 1})

    df = df.drop_duplicates()
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Stage-2 dataset saved →", OUTPUT_PATH)
    print(df["label"].value_counts())

if __name__ == "__main__":
    build_stage2()