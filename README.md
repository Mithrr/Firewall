# Firewall
🔐 AI-Powered Multi-Stage Firewall

A production-style AI firewall that detects and classifies malicious inputs using a multi-stage cascade architecture:
	•	Stage-1: Fast binary classifier (Normal vs Malicious)
	•	Stage-2: Deep learning classifier (SQLi vs XSS)
	•	Cascade Logic: Efficient decision routing
	•	Deployment: FastAPI-based inference API
	•	GPU Acceleration: Apple Silicon (MPS)

🏗 Architecture Overview
                ┌─────────────────────┐
                │      User Input     │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │   Stage-1 (LightGBM)│
                │  Normal vs Malicious│
                └──────────┬──────────┘
                     Normal │ Malicious
                            ▼
                ┌─────────────────────┐
                │  Stage-2 (DistilBERT)│
                │    SQLi vs XSS      │
                └──────────┬──────────┘
                           ▼
                ┌─────────────────────┐
                │  Final Decision API │
                │  ALLOW / BLOCK + Type│
                └─────────────────────┘


⸻

🧠 Methodology
Stage.  | Purpose.              | Why Used
______________________________________________________________________
Stage-1.| Fast filtering.       | Low latency
Stage-2.| Deep classification.  | High precision
Cascade.| Resource optimization.| Avoid heavy model on normal traffic

This reduces computation while maintaining high detection accuracy.

⸻
🧪 Project Workflow

Phase 1 — Dataset Preparation
	•	Collected SQLi, XSS, and Normal datasets
	•	Cleaned malformed rows
	•	Removed NaN values
	•	Standardized text format
	•	Balanced class distribution

Binary Dataset (Stage-1)
0 → Normal
1 → Malicious

Stage-2 Dataset
0 → SQLi
1 → XSS

______________________________________________________________________
Phase 2 — Stage-1 Model (LightGBM + TF-IDF)
	•	Character-level TF-IDF (3–5 ngrams)
	•	LightGBM binary classifier
	•	Early stopping applied
	•	Probability-based thresholding

Result:

High recall for malicious detection.

______________________________________________________________________
Phase 3 — Stage-2 Model (DistilBERT)
	•	Pretrained distilbert-base-uncased
	•	Fine-tuned for SQLi vs XSS
	•	Apple MPS GPU acceleration
	•	CrossEntropyLoss for binary classification

Result:

~99.8% validation accuracy.

______________________________________________________________________
🚀 GPU Acceleration (Apple Silicon)

We enabled MPS (Metal Performance Shaders):
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

Benefits:
	•	2–3× faster training than CPU
	•	No CUDA required
	•	Native Apple GPU utilization

______________________________________________________________________
🛠 Issues Faced & Solutions

1️⃣ Transformer Version Error

Error:
TypeError: unexpected keyword argument 'evaluation_strategy'

Cause:
Transformers >= 4.46 replaced:
evaluation_strategy → eval_strategy

Fix;
eval_strategy="epoch"

2️⃣ Stage-1 Integration Failure

Stage-1 predicted correctly alone, but cascade always returned ALLOW.

Cause:
Binary LightGBM returns probability of class 1 only.

Incorrect:
np.argmax(probs)

Correct:
prob = model.predict(X)[0]
if prob >= 0.5:
    label = 1

3️⃣ Dataset Parsing Errors
 ValueError: cannot convert float NaN to integer
 
Fix:
	•	Drop NaN rows
	•	Validate label column
	•	Explicit casting

4️⃣ MPS Compatibility
	•	Disabled fp16
	•	Kept batch size ≤ 16
	•	Ensured model moved to device

5️⃣ Overfitting Concern

Initial multiclass model collapsed to one class.

Resolution:
	•	Balanced dataset
	•	Stratified split
	•	Reduced epochs
	•	Used proper binary architecture

🔄 Final Cascade Logic
if stage1_label == 0:
    return ALLOW
else:
    attack_type = stage2_predict(text)
    return BLOCK + attack_type

This ensures:
	•	Fast rejection
	•	Deep verification
	•	Clear attack classification

🌐 API Deployment

FastAPI endpoint:
POST /predict
{
    "input": "SELECT * FROM users WHERE id=1 OR 1=1"
}
Response:
{
    "action": "BLOCK",
    "stage1_label": "Malicious",
    "attack_type": "SQLi",
    "confidence": 0.99
}

______________________________________________________________________
📂 Repository Structure

Firewall/
├── app/
│   └── main.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── src/
│   ├── stage1_model.py
│   ├── stage1_inference.py
│   ├── stage2_train.py
│   ├── stage2_inference.py
│   ├── cascade.py
│   ├── build_binary_datasets.py
│   ├── load_and_prepare.py
│   ├── build_stage2_dataset.py
│   ├── build_clean_dataset.py
│   └── augument_sqli_simple.py
├── tests/
|   ├── test_stage1.py
|   ├── test_stage2.py
|   ├── test_firewall.py
├──requirements.txt
└── README.md

______________________________________________________________________
🧪 Performance Summary
Component|Accuracy
Stage-1  |~99% binary
Stage-2  |~99.8% SQLi/XSS
Cascade  |Correct routing

______________________________________________________________________
📐 Software Development Lifecycle — V Model

This project followed the V-Model:
Requirements          →   Acceptance Testing
System Design         →   System Testing
Architecture Design   →   Integration Testing
Module Design         →   Unit Testing
Implementation

Mapping to Our Project
## Software Development Lifecycle — V-Model Mapping

| V-Model Phase          | Project Implementation              |
|------------------------|-------------------------------------|
| Requirement Analysis   | Detect malicious web input          |
| System Design          | Multi-stage AI firewall             |
| Architecture Design    | Cascade ML + DL                     |
| Module Design          | Stage-1, Stage-2 modules            |
| Implementation         | Model training & API development    |
| Unit Testing           | test_stage1.py                      |
| Integration Testing    | test_firewall.py                    |
| System Testing         | API validation                      |
| Acceptance Testing     | Real attack samples validation      |

The V-Model ensured:
	•	Early validation
	•	Clear separation of modules
	•	Structured testing strategy
______________________________________________________________________
🎯 Final Outcome

	•	Multi-stage AI firewall
	•	GPU-accelerated deep classifier
	•	Robust integration logic
	•	Deployment-ready API
	•	Verified via structured V-model validation