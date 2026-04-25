import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACTS_DIR,
    TARGET_COL,
    RANDOM_STATE,
    LOW_RISK_MAX,
    MEDIUM_RISK_MAX
)
from src.data_loader import load_raw_data
from src.preprocessing import clean_data_for_training
from src.feature_engineering import prepare_model_dataframe
from src.training.evaluate import (
    evaluate_predictions,
    threshold_search,
    print_evaluation
)


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Load + prepare data
    df = load_raw_data()
    df_clean = clean_data_for_training(df)
    df_final = prepare_model_dataframe(df_clean)

    # optional save
    processed_path = Path("data/processed/df_final.csv")
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(processed_path, index=False)

    # 2) Split
    X = df_final.drop(columns=[TARGET_COL]).copy()
    y = df_final[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 3) CatBoost categorical columns
    cat_features = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    # 4) Class weights
    class_counts = y_train.value_counts().sort_index()
    neg_count = class_counts[0]
    pos_count = class_counts[1]

    class_weights = [
        len(y_train) / (2 * neg_count),
        len(y_train) / (2 * pos_count)
    ]

    # 5) Train baseline holdout model
    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_state=RANDOM_STATE,
        verbose=100,
        class_weights=class_weights
    )

    model.fit(
        X_train,
        y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test),
        early_stopping_rounds=50
    )

    # 6) Predict probabilities
    y_proba = model.predict_proba(X_test)[:, 1]

    # 7) Threshold search
    threshold_df = threshold_search(y_test, y_proba)
    best_threshold = float(threshold_df.iloc[0]["threshold"])

    print("\n=== THRESHOLD SEARCH RESULTS ===")
    print(threshold_df)
    print(f"\nBest threshold: {best_threshold}")

    # 8) Final evaluation with best threshold
    metrics = evaluate_predictions(y_test, y_proba, threshold=best_threshold)

    print("\n=== HOLDOUT EVALUATION ===")
    print_evaluation(metrics)

    # 9) Feature importance
    feature_importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.get_feature_importance()
    }).sort_values(by="importance", ascending=False)

    print("\n=== TOP 20 FEATURE IMPORTANCE ===")
    print(feature_importance.head(20))

    # 10) Save model
    model_path = ARTIFACTS_DIR / "holdout_catboost_model.cbm"
    model.save_model(model_path)

    # 11) Save metadata
    metadata = {
        "target_column": TARGET_COL,
        "model_type": "CatBoostClassifier",
        "final_threshold": best_threshold,
        "feature_columns": X_train.columns.tolist(),
        "categorical_features": cat_features,
        "class_weights": [float(w) for w in class_weights],
        "risk_bounds": {
            "low_max": LOW_RISK_MAX,
            "medium_max": MEDIUM_RISK_MAX
        }
    }

    metadata_path = ARTIFACTS_DIR / "holdout_model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

    # 12) Save feature importance
    fi_path = ARTIFACTS_DIR / "holdout_feature_importance.csv"
    feature_importance.to_csv(fi_path, index=False)

    # 13) Save scored test sample
    scored_test = X_test.copy()
    scored_test["churn_probability"] = y_proba
    scored_test["churn_prediction"] = (y_proba >= best_threshold).astype(int)

    scored_path = ARTIFACTS_DIR / "holdout_scored_test.csv"
    scored_test.to_csv(scored_path, index=False)

    print("\n=== SAVED FILES ===")
    print("Model file         :", model_path)
    print("Metadata file      :", metadata_path)
    print("Feature importance :", fi_path)
    print("Scored test file   :", scored_path)


if __name__ == "__main__":
    main()