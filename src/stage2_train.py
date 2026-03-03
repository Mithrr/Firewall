# src/stage2_train.py

import os
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from torch.utils.data import Dataset

DATA_PATH = "data/processed/stage2_dataset.csv"
MODEL_OUT = "models/stage2_distilbert"

# -----------------------------
# Detect Device (Apple GPU)
# -----------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)


# -----------------------------
# Dataset
# -----------------------------
class Stage2Dataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128
        )
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


# -----------------------------
# Training
# -----------------------------
def train_stage2():

    df = pd.read_csv(DATA_PATH)

    texts = df["text"].astype(str).tolist()
    labels = df["label"].tolist()

    X_train, X_val, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42
    )

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    train_dataset = Stage2Dataset(X_train, y_train, tokenizer)
    val_dataset = Stage2Dataset(X_val, y_val, tokenizer)

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=3
    )

    model.to(device)

    training_args = TrainingArguments(
        output_dir="tmp",
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=200,
        fp16=False,  # MPS does not fully support fp16
        no_cuda=True if device.type == "mps" else False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    print("\nTraining Stage-2...")
    trainer.train()

    print("\nEvaluating...")
    predictions = trainer.predict(val_dataset)
    preds = predictions.predictions.argmax(axis=1)

    print("\nStage-2 Evaluation:")
    print(classification_report(y_val, preds, digits=4))

    os.makedirs(MODEL_OUT, exist_ok=True)
    model.save_pretrained(MODEL_OUT)
    tokenizer.save_pretrained(MODEL_OUT)

    print("\nStage-2 model saved.")


if __name__ == "__main__":
    train_stage2()