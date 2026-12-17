"""Load the SkyNova Airways customer support Q&A dataset.

Run directly to see an overview:      python load_dataset.py
Or import it from another script:     from load_dataset import load_dataset
"""

from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent / "Airline_QA_Dataset_for_LLM_Training.xlsx"
SHEET_NAME = "QA Dataset"
COLUMNS = ["ID", "Category", "Question", "Answer"]


def load_dataset(path=DATA_FILE):
    """Return the Q&A pairs as a DataFrame with columns ID, Category, Question, Answer."""
    df = pd.read_excel(path, sheet_name=SHEET_NAME)

    missing = [col for col in COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Sheet '{SHEET_NAME}' is missing columns: {missing}")

    # Ignore blank rows and stray spaces, which are easy to add by hand in Excel.
    df = df[COLUMNS].dropna(how="all").reset_index(drop=True)
    for col in COLUMNS:
        df[col] = df[col].str.strip()

    incomplete = df[df.isna().any(axis=1)]
    if not incomplete.empty:
        raise ValueError(f"Rows with empty cells:\n{incomplete}")

    return df


def main():
    df = load_dataset()

    print(f"Loaded {len(df)} question/answer pairs\n")
    print("Questions per category:")
    print(df["Category"].value_counts().to_string())

    print("\nFirst 3 examples:")
    for row in df.head(3).itertuples():
        print(f"\n[{row.ID}] {row.Category}")
        print(f"Q: {row.Question}")
        print(f"A: {row.Answer}")


if __name__ == "__main__":
    main()
