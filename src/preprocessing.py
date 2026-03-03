# src/preprocessing.py

import re
import html
from urllib.parse import unquote

def normalize_payload(payload: str) -> str:
    if payload is None:
        return ""
    s = str(payload)

    # URL decode (multiple rounds)
    for _ in range(2):
        try:
            s = unquote(s)
        except:
            break

    # HTML decode
    try:
        s = html.unescape(s)
    except:
        pass

    # Lowercase
    s = s.lower()

    # Remove excessive whitespace
    s = re.sub(r"\s+", " ", s).strip()

    return s