# src/load_and_prepare.py
import os
import glob
import pandas as pd
from src.preprocessing import normalize_payload   # adjust import if needed
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RAW_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw')
PROCESSED_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
os.makedirs(PROCESSED_DIR, exist_ok=True)

def load_csvs_from(dir_path, required_cols=None):
    """Load all CSVs from dir_path, return single DataFrame (concatenated)."""
    files = glob.glob(os.path.join(dir_path, '*.csv'))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, dtype=str, low_memory=False)
            df['__source_file'] = os.path.basename(f)
            dfs.append(df)
        except Exception as e:
            print(f"Warning: failed to load {f}: {e}")
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()

def standardize_column(df, candidates):
    """Return column name from candidates that exists in df, or None."""
    for c in candidates:
        if c in df.columns:
            return c
    return None

def prepare_combined_dataset():
    # Paths
    sqli_dir = os.path.join(RAW_DIR, 'sqli')
    xss_dir  = os.path.join(RAW_DIR, 'xss')
    csic_dir = os.path.join(RAW_DIR, 'csic')

    # Load data
    df_sqli = load_csvs_from(sqli_dir)
    df_xss  = load_csvs_from(xss_dir)
    df_csic = load_csvs_from(csic_dir)

    # Determine text column heuristics (common names)
    text_candidates = ['payload', 'request', 'param', 'query', 'http_request', 'data', 'input', 'value', 'request_body', 'full_request']
    def extract_text_series(df):
        col = standardize_column(df, text_candidates)
        if col is None:
            # fallback: try first string-like column
            for c in df.columns:
                if df[c].dtype == object:
                    return df[c].astype(str)
            return pd.Series([], dtype=str)
        return df[col].astype(str)

    # Extract and label
    if not df_sqli.empty:
        sqli_text = extract_text_series(df_sqli)
        df_sqli_pre = pd.DataFrame({'text': sqli_text})
        df_sqli_pre['label'] = 1
    else:
        df_sqli_pre = pd.DataFrame(columns=['text','label'])

    if not df_xss.empty:
        xss_text = extract_text_series(df_xss)
        df_xss_pre = pd.DataFrame({'text': xss_text})
        df_xss_pre['label'] = 2
    else:
        df_xss_pre = pd.DataFrame(columns=['text','label'])

    # CSIC dataset typically contains both benign and attack HTTP requests with labels
    if not df_csic.empty:
        csic_text = extract_text_series(df_csic)
        csic_df = pd.DataFrame({'text': csic_text})
        # If CSIC has a column describing attack type, try to use it; else treat as benign
        if 'label' in df_csic.columns:
            # assume CSIC label already usable (map if necessary)
            csic_df['label'] = df_csic['label'].astype(int)
        else:
            csic_df['label'] = 0
    else:
        csic_df = pd.DataFrame(columns=['text','label'])

    # Combine
    combined = pd.concat([df_sqli_pre, df_xss_pre, csic_df], ignore_index=True)
    # Drop empty /nan texts
    combined['text'] = combined['text'].fillna('').astype(str)
    combined = combined[combined['text'].str.strip() != ''].reset_index(drop=True)

    # Normalize
    combined['text_norm'] = combined['text'].apply(normalize_payload)

    # Shuffle
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    # Save
    out_path = os.path.join(PROCESSED_DIR, 'combined_dataset.csv')
    combined.to_csv(out_path, index=False)
    print(f"Saved combined dataset: {out_path}  (rows={len(combined)})")
    return combined

if __name__ == '__main__':
    df = prepare_combined_dataset()