import pandas as pd
df = pd.read_csv("data/processed/stage2_dataset.csv")
print(df["label"].value_counts())