import json
from pathlib import Path

import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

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

    # 5) Optuna objective
    def objective(trial):
        params = {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "random_state": RANDOM_STATE,
            "verbose": 0,
            "class_weights": class_weights,
            "iterations": trial.suggest_int("iterations", 300, 1500),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0),
            "random_strength": trial.suggest_float("random_strength", 0.0, 10.0),
            "border_count": trial.suggest_int("border_count", 32, 255),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 10.0),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
            "grow_policy": trial.suggest_categorical(
                "grow_policy",
                ["SymmetricTree", "Depthwise", "Lossguide"]
            )
        }

        if params["grow_policy"] == "Lossguide":
            params["max_leaves"] = trial.suggest_int("max_leaves", 16, 64)

        model = CatBoostClassifier(**params)

        model.fit(
            X_train,
            y_train,
            cat_features=cat_features,
            eval_set=(X_test, y_test),
            early_stopping_rounds=100,
            use_best_model=True
        )

        y_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)

        return auc

    # 6) Run study
    study = optuna.create_study(direction="maximize", study_name="catboost_churn_auc")
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    print("\n=== BEST TRIAL ===")
    print("Best AUC:", study.best_value)
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"{k}: {v}")

    # 7) Train best model
    best_params = study.best_params.copy()

    model_params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_state": RANDOM_STATE,
        "verbose": 100,
        "class_weights": class_weights,
        **best_params
    }

    best_model = CatBoostClassifier(**model_params)

    best_model.fit(
        X_train,
        y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test),
        early_stopping_rounds=100,
        use_best_model=True
    )

    # 8) Evaluate
    y_proba = best_model.predict_proba(X_test)[:, 1]

    threshold_df = threshold_search(y_test, y_proba)
    best_threshold = float(threshold_df.iloc[0]["threshold"])

    print("\n=== THRESHOLD SEARCH RESULTS ===")
    print(threshold_df)
    print(f"\nBest threshold: {best_threshold}")

    metrics = evaluate_predictions(y_test, y_proba, threshold=best_threshold)

    print("\n=== OPTUNA MODEL EVALUATION ===")
    print_evaluation(metrics)

    # 9) Feature importance
    feature_importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": best_model.get_feature_importance()
    }).sort_values(by="importance", ascending=False)

    print("\n=== TOP 20 FEATURE IMPORTANCE ===")
    print(feature_importance.head(20))

    # 10) Save model
    model_path = ARTIFACTS_DIR / "catboost_churn_model.cbm"
    best_model.save_model(model_path)

    # 11) Save metadata
    metadata = {
        "target_column": TARGET_COL,
        "model_type": "CatBoostClassifier",
        "final_threshold": best_threshold,
        "feature_columns": X_train.columns.tolist(),
        "categorical_features": cat_features,
        "class_weights": [float(w) for w in class_weights],
        "best_optuna_params": best_params,
        "risk_bounds": {
            "low_max": LOW_RISK_MAX,
            "medium_max": MEDIUM_RISK_MAX
        }
    }

    metadata_path = ARTIFACTS_DIR / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4, default=str)

    # 12) Save feature importance
    fi_path = ARTIFACTS_DIR / "feature_importance.csv"
    feature_importance.to_csv(fi_path, index=False)

    # 13) Save scored test sample
    scored_test = X_test.copy()
    scored_test["churn_probability"] = y_proba
    scored_test["churn_prediction"] = (y_proba >= best_threshold).astype(int)

    scored_path = ARTIFACTS_DIR / "sample_scored_customers.csv"
    scored_test.to_csv(scored_path, index=False)

    # 14) Save Optuna study summary
    study_path = ARTIFACTS_DIR / "optuna_best_params.json"
    with open(study_path, "w", encoding="utf-8") as f:
        json.dump({
            "best_value": study.best_value,
            "best_params": study.best_params
        }, f, ensure_ascii=False, indent=4, default=str)

    print("\n=== SAVED FILES ===")
    print("Model file         :", model_path)
    print("Metadata file      :", metadata_path)
    print("Feature importance :", fi_path)
    print("Scored test file   :", scored_path)
    print("Optuna params      :", study_path)


if __name__ == "__main__":
    main()