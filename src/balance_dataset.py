import pandas as pd
import os

IN_PATH = "data/processed/combined_multiclass.csv"
OUT_PATH = "data/processed/combined_multiclass_balanced.csv"

def balance():
    df = pd.read_csv(IN_PATH)

    counts = df["label"].value_counts()
    min_count = counts.min()

    balanced = (
        df.groupby("label", group_keys=False)
          .apply(lambda x: x.sample(min_count, random_state=42))
    )

    balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)

    balanced.to_csv(OUT_PATH, index=False)

    print("Balanced dataset saved.")
    print(balanced["label"].value_counts())

if __name__ == "__main__":
    balance()
