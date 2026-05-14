# src/build_binary_dataset.py

import os
import pandas as pd

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
OUT_FILE = "combined_binary.csv"


def safe_int(x):
    try:
        return int(float(x))
    except:
        return None


def build_binary():

    rows = []

    # -------------------------
    # SQLi
    # -------------------------
    sqli_dir = os.path.join(RAW_DIR, "sqli")
    if os.path.exists(sqli_dir):
        for file in os.listdir(sqli_dir):
            path = os.path.join(sqli_dir, file)
            df = pd.read_csv(path)

            # Detect schema
            if "Sentence" in df.columns:
                text_col = "Sentence"
                label_col = "Label"
            elif "payload" in df.columns:
                text_col = "payload"
                label_col = "label"
            else:
                continue

            for _, row in df.iterrows():

                text = row[text_col]
                label = row[label_col]

                if pd.isna(text):
                    continue

                text = str(text).strip()
                if len(text) < 3:
                    continue

                # Try numeric label
                numeric_label = safe_int(label)

                if numeric_label is not None:
                    if numeric_label == 1:
                        rows.append((text, 1))
                    else:
                        rows.append((text, 0))
                else:
                    # Handle string labels like "norm"
                    if isinstance(label, str):
                        if label.lower() in ["norm", "normal"]:
                            rows.append((text, 0))
                        else:
                            rows.append((text, 1))

    # -------------------------
    # XSS
    # -------------------------
    xss_dir = os.path.join(RAW_DIR, "xss")
    if os.path.exists(xss_dir):
        for file in os.listdir(xss_dir):
            path = os.path.join(xss_dir, file)
            df = pd.read_csv(path)

            if "Sentence" not in df.columns:
                continue

            for _, row in df.iterrows():

                text = row["Sentence"]
                label = row["Label"]

                if pd.isna(text):
                    continue

                text = str(text).strip()
                if len(text) < 3:
                    continue

                numeric_label = safe_int(label)

                if numeric_label == 1:
                    rows.append((text, 1))
                else:
                    rows.append((text, 0))

    # -------------------------
    # Final dataframe
    # -------------------------
    df = pd.DataFrame(rows, columns=["text", "label"])

    df = df.dropna()
    df = df.drop_duplicates()
    df = df[df["text"].str.strip() != ""]
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, OUT_FILE)
    df.to_csv(path, index=False)

    print("\nSaved →", path)
    print("\nLabel distribution:")
    print(df["label"].value_counts())


if __name__ == "__main__":
    build_binary()