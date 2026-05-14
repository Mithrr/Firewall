# src/build_clean_dataset.py

import os
import pandas as pd

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
OUT_FILE = "combined_multiclass.csv"

def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except:
        try:
            return pd.read_csv(path, encoding="latin1")
        except:
            return None

def build_dataset():
    rows = []

    # ==========================
    # SQLi DATA
    # ==========================
    sqli_dir = os.path.join(RAW_DIR, "sqli")
    if os.path.exists(sqli_dir):
        for file in os.listdir(sqli_dir):
            path = os.path.join(sqli_dir, file)
            df = safe_read_csv(path)
            if df is None:
                continue

            # Possible column names
            if "Sentence" in df.columns:
                texts = df["Sentence"]
                labels = df["Label"]

            elif "payload" in df.columns:
                texts = df["payload"]
                labels = df["label"]

            else:
                continue

            for t, l in zip(texts, labels):
                if pd.isna(t) or pd.isna(l):
                    continue

                try:
                    l = int(l)
                except:
                    continue

                t = str(t).strip()
                if len(t) < 3:
                    continue

                if l == 1:
                    rows.append((t, 1))  # SQLi
                else:
                    rows.append((t, 0))  # Normal

    # ==========================
    # XSS DATA
    # ==========================
    xss_dir = os.path.join(RAW_DIR, "xss")
    if os.path.exists(xss_dir):
        for file in os.listdir(xss_dir):
            path = os.path.join(xss_dir, file)
            df = safe_read_csv(path)
            if df is None:
                continue

            if "Sentence" in df.columns:
                texts = df["Sentence"]
                labels = df["Label"]
            else:
                continue

            for t, l in zip(texts, labels):
                if pd.isna(t) or pd.isna(l):
                    continue

                try:
                    l = int(l)
                except:
                    continue

                t = str(t).strip()
                if len(t) < 3:
                    continue

                if l == 1:
                    rows.append((t, 2))  # XSS
                else:
                    rows.append((t, 0))  # Normal

    # ==========================
    # FINAL DATAFRAME
    # ==========================
    df = pd.DataFrame(rows, columns=["text", "label"])

    # Remove duplicates
    df = df.drop_duplicates()

    # Remove obvious junk rows
    df = df[~df["text"].str.lower().isin(["normal", "anomalous", "nan"])]

    # Remove empty strings
    df = df[df["text"].str.strip() != ""]

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Save
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, OUT_FILE)
    df.to_csv(out_path, index=False)

    print(f"\nSaved dataset → {out_path}")
    print("\nLabel distribution:")
    print(df["label"].value_counts())


if __name__ == "__main__":
    build_dataset()