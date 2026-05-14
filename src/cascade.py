# src/cascade.py

from src.stage1_inference import predict_stage1
from src.stage2_inference import predict_stage2


def firewall_predict(text):

    s1_label, s1_conf = predict_stage1(text)

    # Stage-1: 0 = Normal
    if s1_label == 0:
        return {
            "action": "ALLOW",
            "stage1_label": "Normal",
            "stage1_conf": s1_conf,
            "attack_type": None,
            "stage2_conf": None
        }

    # If malicious → go to Stage-2
    attack_type, s2_conf = predict_stage2(text)

    return {
        "action": "BLOCK",
        "stage1_label": "Malicious",
        "stage1_conf": s1_conf,
        "attack_type": attack_type,
        "stage2_conf": s2_conf
    }