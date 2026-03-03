import pandas as pd

DATA_PATH = "data/processed/combined_binary.csv"

simple_sqli = [
    "' OR 1=1 --",
    "' OR '1'='1",
    "admin' --",
    "' UNION SELECT password FROM users --",
    "1 OR 1=1",
    "id=1 OR 1=1",
    "' OR 1=1#",
    "' OR 1=1/*",
    "' OR ''='",
    "UNION SELECT username, password FROM users",
]

df = pd.read_csv(DATA_PATH)

# Add these as malicious
extra = pd.DataFrame({
    "text": simple_sqli,
    "label": [1]*len(simple_sqli)
})

df = pd.concat([df, extra], ignore_index=True)
df = df.drop_duplicates()

df.to_csv(DATA_PATH, index=False)

print("Added simple SQLi patterns.")