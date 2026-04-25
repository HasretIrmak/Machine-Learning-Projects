import pandas as pd


def convert_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "total_charges" in df.columns:
        df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    return df


def fill_total_charges_for_new_customers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "tenure_months" in df.columns and "total_charges" in df.columns:
        mask = df["total_charges"].isna() & (df["tenure_months"] == 0)
        df.loc[mask, "total_charges"] = 0
    return df


def drop_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) == 1]
    return df.drop(columns=constant_cols)


def drop_id_and_leakage_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    drop_cols = ["customerid", "churn_label", "churn_score", "churn_reason"]
    existing_cols = [col for col in drop_cols if col in df.columns]
    return df.drop(columns=existing_cols)


def clean_data_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """
    Training-time preprocessing.
    Here we can safely drop constant columns because the full training data is used.
    """
    df = df.copy()
    df = convert_total_charges(df)
    df = fill_total_charges_for_new_customers(df)
    df = drop_constant_columns(df)
    df = drop_id_and_leakage_columns(df)
    return df


def clean_data_for_inference(df: pd.DataFrame) -> pd.DataFrame:
    """
    Inference-time preprocessing.
    DO NOT drop constant columns here, because small batches / single rows
    may make required columns appear constant and break feature engineering.
    """
    df = df.copy()
    df = convert_total_charges(df)
    df = fill_total_charges_for_new_customers(df)
    df = drop_id_and_leakage_columns(df)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Backward-compatible default:
    use training cleaning.
    """
    return clean_data_for_training(df)