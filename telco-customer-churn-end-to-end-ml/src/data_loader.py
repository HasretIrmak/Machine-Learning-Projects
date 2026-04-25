import pandas as pd
from .config import RAW_DATA_FILE


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace(r"[^a-zA-Z0-9_]", "", regex=True)
    )
    return df


def load_raw_data(file_path=None) -> pd.DataFrame:
    """
    Load raw Telco churn dataset from Excel file and standardize column names.
    """
    path = file_path if file_path is not None else RAW_DATA_FILE
    df = pd.read_excel(path)
    df = standardize_columns(df)
    return df