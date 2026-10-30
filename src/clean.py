"""Clean the raw file: tidy column names, add a campaign-order index and a binary target."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bank-additional-full.csv"
OUT = ROOT / "data" / "processed" / "bank_clean.csv"

def main():
    df = pd.read_csv(RAW, sep=";")
    df.columns = [c.replace(".", "_") for c in df.columns]
    # Rows are ordered by contact date (May 2008 to Nov 2010), but no year column exists.
    df["row_order"] = range(len(df))
    df["subscribed"] = (df["y"] == "yes").astype(int)
    df["previously_contacted"] = (df["pdays"] != 999).astype(int)
    df = df.drop(columns=["y"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"{len(df):,} rows, subscription rate {df.subscribed.mean():.1%} -> {OUT}")

if __name__ == "__main__":
    main()
