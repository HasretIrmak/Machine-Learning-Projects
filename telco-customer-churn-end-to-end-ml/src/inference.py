import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from .config import (
    MODEL_FILE,
    METADATA_FILE,
    LOW_RISK_MAX,
    MEDIUM_RISK_MAX,
    DEFAULT_THRESHOLD,
)
from .preprocessing import clean_data_for_inference
from .feature_engineering import prepare_model_dataframe


def load_model_and_metadata(model_path=None, metadata_path=None):
    model_path = model_path if model_path is not None else MODEL_FILE
    metadata_path = metadata_path if metadata_path is not None else METADATA_FILE

    model = CatBoostClassifier()
    model.load_model(model_path)

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


def assign_risk_segment(prob, low_max=LOW_RISK_MAX, medium_max=MEDIUM_RISK_MAX):
    if prob < low_max:
        return "low"
    elif prob < medium_max:
        return "medium"
    return "high"


def align_to_training_features(df: pd.DataFrame, expected_columns: list) -> pd.DataFrame:
    df_aligned = df.copy()

    for col in expected_columns:
        if col not in df_aligned.columns:
            df_aligned[col] = np.nan

    extra_cols = [col for col in df_aligned.columns if col not in expected_columns]
    if extra_cols:
        df_aligned = df_aligned.drop(columns=extra_cols)

    df_aligned = df_aligned[expected_columns]
    return df_aligned


def predict_from_raw_dataframe(
    df_raw: pd.DataFrame,
    model=None,
    metadata=None,
    threshold: float = None,
) -> pd.DataFrame:
    """
    Raw dataframe -> clean -> feature engineering -> align -> predict
    """
    if model is None or metadata is None:
        model, metadata = load_model_and_metadata()

    expected_columns = metadata["feature_columns"]
    risk_bounds = metadata.get(
        "risk_bounds",
        {"low_max": LOW_RISK_MAX, "medium_max": MEDIUM_RISK_MAX},
    )

    if threshold is None:
        threshold = float(metadata.get("final_threshold", DEFAULT_THRESHOLD))

    original_df = df_raw.copy()

    df_cleaned = clean_data_for_inference(df_raw)
    df_model = prepare_model_dataframe(df_cleaned)
    X_ready = align_to_training_features(df_model, expected_columns)

    probs = model.predict_proba(X_ready)[:, 1]
    preds = (probs >= threshold).astype(int)
    segments = [
        assign_risk_segment(
            p,
            low_max=risk_bounds["low_max"],
            medium_max=risk_bounds["medium_max"],
        )
        for p in probs
    ]

    result = original_df.copy()
    result["churn_probability"] = probs
    result["churn_prediction"] = preds
    result["churn_risk_segment"] = segments

    return result


def predict_single_customer(customer_dict: dict, model=None, metadata=None) -> pd.DataFrame:
    df_one = pd.DataFrame([customer_dict])
    return predict_from_raw_dataframe(df_one, model=model, metadata=metadata)


def sample_random_customers(df_raw: pd.DataFrame, n: int = 5, random_state: int = 42) -> pd.DataFrame:
    n = min(n, len(df_raw))
    return df_raw.sample(n=n, random_state=random_state).copy()


def select_rows_by_index(df_raw: pd.DataFrame, row_indices: list[int]) -> pd.DataFrame:
    valid_indices = [idx for idx in row_indices if 0 <= idx < len(df_raw)]
    return df_raw.iloc[valid_indices].copy()


def select_rows_by_range(df_raw: pd.DataFrame, start_idx: int, end_idx: int) -> pd.DataFrame:
    start_idx = max(0, start_idx)
    end_idx = min(len(df_raw) - 1, end_idx)
    if start_idx > end_idx:
        return pd.DataFrame(columns=df_raw.columns)
    return df_raw.iloc[start_idx:end_idx + 1].copy()


def generate_risk_drivers(scored_df: pd.DataFrame) -> pd.DataFrame:
    """
    Rule-based explanation of why a customer may be at risk.
    """
    df = scored_df.copy()
    risk_drivers = []

    for _, row in df.iterrows():
        drivers = []

        if row.get("contract") == "Month-to-month":
            drivers.append("Month-to-month contract")

        if row.get("tenure_months", 999) <= 6:
            drivers.append("Low tenure")

        if row.get("payment_method") == "Electronic check":
            drivers.append("Electronic check payment")

        if row.get("tech_support") == "No":
            drivers.append("No tech support")

        if row.get("online_security") == "No":
            drivers.append("No online security")

        if row.get("online_backup") == "No":
            drivers.append("No online backup")

        if row.get("internet_service") == "Fiber optic":
            drivers.append("Fiber optic service")

        if row.get("dependents") == "No":
            drivers.append("No dependents")

        if row.get("monthly_charges", 0) >= 80:
            drivers.append("High monthly charges")

        if not drivers:
            drivers.append("No strong churn drivers detected")

        risk_drivers.append(" | ".join(drivers))

    df["risk_drivers"] = risk_drivers
    return df


def generate_retention_recommendations(scored_df: pd.DataFrame) -> pd.DataFrame:
    """
    Rule-based retention actions with priority and explanation.
    """
    df = scored_df.copy()

    recommendation_list = []
    priority_list = []
    summary_list = []

    for _, row in df.iterrows():
        recs = []
        priorities = []

        # High priority actions
        if row.get("contract") == "Month-to-month":
            recs.append("Offer a discounted 1-year or 2-year contract to reduce flexibility-driven churn.")
            priorities.append("High")

        if row.get("payment_method") == "Electronic check":
            recs.append("Promote automatic payment setup with a small financial incentive.")
            priorities.append("High")

        if row.get("tenure_months", 999) <= 6:
            recs.append("Launch an onboarding retention journey for new customers.")
            priorities.append("High")

        # Medium priority actions
        if row.get("tech_support") == "No":
            recs.append("Offer a free tech support trial or discounted support package.")
            priorities.append("Medium")

        if row.get("online_security") == "No":
            recs.append("Promote an online security add-on bundle.")
            priorities.append("Medium")

        if row.get("online_backup") == "No":
            recs.append("Offer backup service as part of a protection bundle.")
            priorities.append("Medium")

        if row.get("internet_service") == "Fiber optic":
            recs.append("Review fiber plan satisfaction and consider pricing/service quality outreach.")
            priorities.append("Medium")

        if row.get("dependents") == "No":
            recs.append("Use personalized retention messaging focused on individual value.")
            priorities.append("Low")

        if row.get("monthly_charges", 0) >= 80:
            recs.append("Consider a pricing review, loyalty discount, or bundled plan optimization.")
            priorities.append("Medium")

        # Fallback
        if not recs:
            recs.append("Maintain regular engagement and monitor behavior.")
            priorities.append("Low")

        recommendation_list.append(" || ".join(recs[:3]))
        priority_list.append(" | ".join(priorities[:3]))
        summary_list.append(recs[0])

    df["retention_recommendation"] = recommendation_list
    df["recommendation_priority"] = priority_list
    df["primary_action"] = summary_list

    return df


def get_local_shap_explanations(
    df_raw: pd.DataFrame,
    model=None,
    metadata=None,
    top_n: int = 8,
) -> pd.DataFrame:
    """
    Compute local SHAP-like feature contributions using CatBoost's ShapValues output.
    Returns top positive/negative drivers per row.
    """
    if model is None or metadata is None:
        model, metadata = load_model_and_metadata()

    expected_columns = metadata["feature_columns"]
    categorical_features = metadata.get("categorical_features", [])

    df_cleaned = clean_data_for_inference(df_raw)
    df_model = prepare_model_dataframe(df_cleaned)
    X_ready = align_to_training_features(df_model, expected_columns)

    # CatBoost SHAP needs Pool for categorical safety
    pool = Pool(
        data=X_ready,
        cat_features=[col for col in categorical_features if col in X_ready.columns],
    )

    shap_values = model.get_feature_importance(
        data=pool,
        type="ShapValues",
    )

    # Last column is expected value, exclude it
    shap_contrib = shap_values[:, :-1]
    feature_names = X_ready.columns.tolist()

    explanations = []

    for row_idx in range(X_ready.shape[0]):
        row_vals = shap_contrib[row_idx]

        row_df = pd.DataFrame({
            "feature": feature_names,
            "shap_value": row_vals,
        })

        row_df["abs_shap"] = row_df["shap_value"].abs()
        row_df = row_df.sort_values("abs_shap", ascending=False).head(top_n)

        positive_drivers = row_df[row_df["shap_value"] > 0]["feature"].tolist()
        negative_drivers = row_df[row_df["shap_value"] < 0]["feature"].tolist()

        explanations.append({
            "top_features": " | ".join(row_df["feature"].tolist()),
            "positive_drivers": " | ".join(positive_drivers) if positive_drivers else "None",
            "negative_drivers": " | ".join(negative_drivers) if negative_drivers else "None",
        })

    explanation_df = pd.DataFrame(explanations)
    result = df_raw.reset_index(drop=True).copy()
    result = pd.concat([result, explanation_df], axis=1)

    return result