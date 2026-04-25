import numpy as np
import pandas as pd


def yes_no_to_binary(series):
    return series.map({"Yes": 1, "No": 0})


def service_to_binary(series):
    return series.map({
        "Yes": 1,
        "No": 0,
        "No internet service": 0,
        "No phone service": 0
    })


def create_tenure_group(series):
    return pd.cut(
        series,
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0_6", "7_12", "13_24", "25_48", "49_72"]
    )


def create_monthly_charge_group(series):
    return pd.cut(
        series,
        bins=[0, 30, 60, 90, 200],
        labels=["low", "medium", "high", "very_high"],
        include_lowest=True
    )


def create_total_charge_group(series):
    return pd.cut(
        series,
        bins=[-1, 500, 2000, 5000, 10000],
        labels=["low", "medium", "high", "very_high"]
    )


def create_cltv_group(series):
    return pd.cut(
        series,
        bins=[-1, 3000, 4000, 5000, 7000],
        labels=["q1_low", "q2_midlow", "q3_midhigh", "q4_high"]
    )


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df_fe = df.copy()

    # Binary helper features
    df_fe["gender_bin"] = df_fe["gender"].map({"Male": 1, "Female": 0})
    df_fe["senior_citizen_bin"] = yes_no_to_binary(df_fe["senior_citizen"])
    df_fe["partner_bin"] = yes_no_to_binary(df_fe["partner"])
    df_fe["dependents_bin"] = yes_no_to_binary(df_fe["dependents"])
    df_fe["phone_service_bin"] = yes_no_to_binary(df_fe["phone_service"])
    df_fe["paperless_billing_bin"] = yes_no_to_binary(df_fe["paperless_billing"])

    service_cols = [
        "multiple_lines",
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies"
    ]

    for col in service_cols:
        df_fe[f"{col}_bin"] = service_to_binary(df_fe[col])

    # Service flags
    df_fe["has_internet"] = (df_fe["internet_service"] != "No").astype(int)
    df_fe["has_phone"] = (df_fe["phone_service"] == "Yes").astype(int)
    df_fe["has_fiber"] = (df_fe["internet_service"] == "Fiber optic").astype(int)
    df_fe["has_dsl"] = (df_fe["internet_service"] == "DSL").astype(int)

    addon_cols_bin = [
        "online_security_bin",
        "online_backup_bin",
        "device_protection_bin",
        "tech_support_bin",
        "streaming_tv_bin",
        "streaming_movies_bin"
    ]

    # Service counts
    df_fe["num_online_services"] = df_fe[addon_cols_bin].sum(axis=1)
    df_fe["num_total_services"] = df_fe[
        ["phone_service_bin", "multiple_lines_bin"] + addon_cols_bin
    ].sum(axis=1)
    df_fe["streaming_services_count"] = df_fe[
        ["streaming_tv_bin", "streaming_movies_bin"]
    ].sum(axis=1)
    df_fe["support_security_count"] = df_fe[
        ["online_security_bin", "tech_support_bin", "device_protection_bin", "online_backup_bin"]
    ].sum(axis=1)

    # Customer profile
    df_fe["is_single"] = ((df_fe["partner"] == "No") & (df_fe["dependents"] == "No")).astype(int)
    df_fe["has_family"] = ((df_fe["partner"] == "Yes") | (df_fe["dependents"] == "Yes")).astype(int)
    df_fe["senior_no_dependents"] = ((df_fe["senior_citizen"] == "Yes") & (df_fe["dependents"] == "No")).astype(int)

    # Charge / tenure
    df_fe["avg_monthly_spend_from_total"] = np.where(
        df_fe["tenure_months"] > 0,
        df_fe["total_charges"] / df_fe["tenure_months"],
        0
    )

    df_fe["charge_difference"] = df_fe["monthly_charges"] - df_fe["avg_monthly_spend_from_total"]

    df_fe["is_new_customer"] = (df_fe["tenure_months"] <= 6).astype(int)
    df_fe["is_long_term_customer"] = (df_fe["tenure_months"] >= 24).astype(int)
    df_fe["is_high_monthly_charge"] = (df_fe["monthly_charges"] >= df_fe["monthly_charges"].median()).astype(int)
    df_fe["is_high_total_charge"] = (df_fe["total_charges"] >= df_fe["total_charges"].median()).astype(int)

    # Segmentation
    df_fe["tenure_group"] = create_tenure_group(df_fe["tenure_months"])
    df_fe["monthly_charge_group"] = create_monthly_charge_group(df_fe["monthly_charges"])
    df_fe["total_charge_group"] = create_total_charge_group(df_fe["total_charges"])
    df_fe["cltv_group"] = create_cltv_group(df_fe["cltv"])

    # Contract & payment
    df_fe["is_month_to_month"] = (df_fe["contract"] == "Month-to-month").astype(int)
    df_fe["is_one_year"] = (df_fe["contract"] == "One year").astype(int)
    df_fe["is_two_year"] = (df_fe["contract"] == "Two year").astype(int)

    df_fe["is_electronic_check"] = (df_fe["payment_method"] == "Electronic check").astype(int)
    df_fe["is_automatic_payment"] = df_fe["payment_method"].isin([
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]).astype(int)

    # Combination features
    df_fe["fiber_month_to_month"] = (
        (df_fe["internet_service"] == "Fiber optic") &
        (df_fe["contract"] == "Month-to-month")
    ).astype(int)

    df_fe["electronic_check_month_to_month"] = (
        (df_fe["payment_method"] == "Electronic check") &
        (df_fe["contract"] == "Month-to-month")
    ).astype(int)

    df_fe["high_charge_fiber"] = (
        (df_fe["internet_service"] == "Fiber optic") &
        (df_fe["monthly_charges"] >= df_fe["monthly_charges"].median())
    ).astype(int)

    df_fe["no_support_high_risk"] = (
        (df_fe["tech_support_bin"] == 0) &
        (df_fe["online_security_bin"] == 0) &
        (df_fe["internet_service"] != "No")
    ).astype(int)

    return df_fe


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    df_final = df.copy()

    drop_cols_final = [
        "zip_code",
        "latitude",
        "longitude",
        "city",
        "gender_bin",
        "partner_bin",
        "dependents_bin",
        "phone_service_bin",
        "paperless_billing_bin",
        "senior_citizen_bin",
        "has_phone",
        "has_internet",
        "has_dsl",
        "has_fiber",
        "avg_monthly_spend_from_total",
        "has_family",
        "num_total_services",
        "support_security_count",
        "high_charge_fiber",
        "charge_difference"
    ]

    df_final = df_final.drop(
        columns=[col for col in drop_cols_final if col in df_final.columns],
        errors="ignore"
    )

    return df_final


def prepare_model_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline:
    clean raw-cleaned dataframe -> create features -> select final features
    """
    df_fe = create_features(df)
    df_final = select_features(df_fe)
    return df_final