import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier

from src.config import (
    ARTIFACTS_DIR,
    TARGET_COL,
    RANDOM_STATE,
    LOW_RISK_MAX,
    MEDIUM_RISK_MAX,
    DEFAULT_THRESHOLD
)
from src.data_loader import load_raw_data
from src.preprocessing import clean_data_for_training
from src.feature_engineering import prepare_model_dataframe


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Load raw data
    df = load_raw_data()
    print("Raw shape:", df.shape)

    # 2) Clean + feature engineering
    df_clean = clean_data_for_training(df)
    df_final = prepare_model_dataframe(df_clean)

    print("Final modeling dataframe shape:", df_final.shape)

    # Optional save
    processed_path = Path("data/processed/final_model_dataframe.csv")
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(processed_path, index=False)

    # 3) Split X / y
    X = df_final.drop(columns=[TARGET_COL]).copy()
    y = df_final[TARGET_COL].copy()

    # 4) CatBoost categorical columns
    cat_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    # 5) Class weights
    class_counts = y.value_counts().sort_index()
    neg_count = class_counts[0]
    pos_count = class_counts[1]

    class_weights = [
        len(y) / (2 * neg_count),
        len(y) / (2 * pos_count)
    ]

    # 6) Load best Optuna params
    optuna_params_path = ARTIFACTS_DIR / "optuna_best_params.json"

    if optuna_params_path.exists():
        with open(optuna_params_path, "r", encoding="utf-8") as f:
            optuna_info = json.load(f)
        best_params = optuna_info["best_params"]
        print("Loaded Optuna best params.")
    else:
        raise FileNotFoundError(
            f"Optuna best params file not found: {optuna_params_path}\n"
            "Please run train_optuna.py first."
        )

    # 7) Load threshold from main metadata if exists
    metadata_path_existing = ARTIFACTS_DIR / "model_metadata.json"
    final_threshold = DEFAULT_THRESHOLD

    if metadata_path_existing.exists():
        with open(metadata_path_existing, "r", encoding="utf-8") as f:
            existing_metadata = json.load(f)
        final_threshold = float(existing_metadata.get("final_threshold", DEFAULT_THRESHOLD))

    print("Final threshold:", final_threshold)

    # 8) Train final deployment model on FULL DATA
    model_params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_state": RANDOM_STATE,
        "verbose": 100,
        "class_weights": class_weights,
        **best_params
    }

    final_model = CatBoostClassifier(**model_params)

    final_model.fit(
        X,
        y,
        cat_features=cat_features
    )

    # 9) Feature importance
    feature_importance = pd.DataFrame({
        "feature": X.columns,
        "importance": final_model.get_feature_importance()
    }).sort_values(by="importance", ascending=False)

    # 10) Save model
    final_model_path = ARTIFACTS_DIR / "final_deployment_model.cbm"
    final_model.save_model(final_model_path)

    # 11) Save metadata
    final_metadata = {
        "target_column": TARGET_COL,
        "model_type": "CatBoostClassifier",
        "model_purpose": "deployment_final_model",
        "final_threshold": float(final_threshold),
        "feature_columns": X.columns.tolist(),
        "categorical_features": cat_features,
        "class_weights": [float(w) for w in class_weights],
        "best_optuna_params": best_params,
        "risk_bounds": {
            "low_max": LOW_RISK_MAX,
            "medium_max": MEDIUM_RISK_MAX
        },
        "train_shape": [int(X.shape[0]), int(X.shape[1])]
    }

    final_metadata_path = ARTIFACTS_DIR / "final_deployment_metadata.json"
    with open(final_metadata_path, "w", encoding="utf-8") as f:
        json.dump(final_metadata, f, ensure_ascii=False, indent=4, default=str)

    # 12) Save feature importance
    final_fi_path = ARTIFACTS_DIR / "final_deployment_feature_importance.csv"
    feature_importance.to_csv(final_fi_path, index=False)

    # 13) Save scored full dataset
    full_proba = final_model.predict_proba(X)[:, 1]
    full_pred = (full_proba >= final_threshold).astype(int)

    scored_df = X.copy()
    scored_df["churn_probability"] = full_proba
    scored_df["churn_prediction"] = full_pred

    scored_output_path = ARTIFACTS_DIR / "final_deployment_scored_dataset.csv"
    scored_df.to_csv(scored_output_path, index=False)

    # 14) Print summary
    print("\n=== FINAL DEPLOYMENT MODEL READY ===")
    print("Model file         :", final_model_path)
    print("Metadata file      :", final_metadata_path)
    print("Feature importance :", final_fi_path)
    print("Scored dataset     :", scored_output_path)

    print("\n=== TOP 15 FEATURE IMPORTANCE ===")
    print(feature_importance.head(15))


if __name__ == "__main__":
    main()