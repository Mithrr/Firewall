from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch

MODEL_PATH = "models/stage2_distilbert"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()


def predict_stage2(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        conf, pred = torch.max(probs, dim=1)

    label_map = {
        0: "SQLi",
        1: "XSS"
    }

    return label_map[int(pred)], float(conf)


# ---- Test Samples ----
tests = [
    "SELECT * FROM users WHERE id=1 OR 1=1",
    "' OR 1=1 --",
    "<script>alert('x')</script>",
    "<img src=x onerror=alert(1)>"
]

for t in tests:
    label, conf = predict_stage2(t)
    print(t)
    print("Predicted:", label, "| Confidence:", conf)
    print("-" * 50)