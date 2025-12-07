# utils.py

import pandas as pd

def save_processed(df, path):
    df.to_csv(path, index=False)
    print(f"Saved processed dataset to: {path}")
