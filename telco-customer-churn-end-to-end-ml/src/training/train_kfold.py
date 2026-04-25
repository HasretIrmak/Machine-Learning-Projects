import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold

from src.config import (
    ARTIFACTS_DIR,
    TARGET_COL,
    RANDOM_STATE
)
from src.data_loader import load_raw_data
from src.preprocessing import clean_data_for_training
from src.feature_engineering import prepare_model_dataframe
from src.training.evaluate import evaluate_predictions


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    kfold_dir = ARTIFACTS_DIR / "kfold_models"
    kfold_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load + prepare data
    df = load_raw_data()
    df_clean = clean_data_for_training(df)
    df_final = prepare_model_dataframe(df_clean)

    processed_path = Path("data/processed/df_final.csv")
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(processed_path, index=False)

    # 2) X / y
    X = df_final.drop(columns=[TARGET_COL]).copy()
    y = df_final[TARGET_COL].copy()

    # 3) CatBoost categorical columns
    cat_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    # 4) Class weights
    class_counts = y.value_counts().sort_index()
    neg_count = class_counts[0]
    pos_count = class_counts[1]

    class_weights = [
        len(y) / (2 * neg_count),
        len(y) / (2 * pos_count)
    ]

    # 5) Load Optuna best params if exists
    optuna_params_path = ARTIFACTS_DIR / "optuna_best_params.json"

    if optuna_params_path.exists():
        with open(optuna_params_path, "r", encoding="utf-8") as f:
            optuna_info = json.load(f)
        best_params = optuna_info["best_params"]
        print("Loaded Optuna best params.")
    else:
        best_params = {
            "iterations": 1000,
            "depth": 6,
            "learning_rate": 0.03,
            "l2_leaf_reg": 5.0,
            "random_strength": 1.0,
            "border_count": 128,
            "bagging_temperature": 1.0,
            "min_data_in_leaf": 1,
            "grow_policy": "SymmetricTree"
        }
        print("Optuna params not found. Using fallback params.")

    # 6) K-Fold setup
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    threshold = 0.60
    fold_results = []

    best_auc = -1
    best_fold = None
    best_model_path = None

    # 7) K-Fold loop
    for fold, (train_idx, valid_idx) in enumerate(kf.split(X, y), start=1):
        print(f"\n{'='*80}")
        print(f"FOLD {fold}")

        X_train_fold = X.iloc[train_idx].copy()
        X_valid_fold = X.iloc[valid_idx].copy()
        y_train_fold = y.iloc[train_idx].copy()
        y_valid_fold = y.iloc[valid_idx].copy()

        model_params = {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "random_state": RANDOM_STATE,
            "verbose": 100,
            "class_weights": class_weights,
            **best_params
        }

        model = CatBoostClassifier(**model_params)

        model.fit(
            X_train_fold,
            y_train_fold,
            cat_features=cat_features,
            eval_set=(X_valid_fold, y_valid_fold),
            early_stopping_rounds=100,
            use_best_model=True
        )

        y_proba = model.predict_proba(X_valid_fold)[:, 1]
        metrics = evaluate_predictions(y_valid_fold, y_proba, threshold=threshold)

        cm = metrics["confusion_matrix"]
        tn, fp, fn, tp = cm.ravel()

        fold_result = {
            "fold": fold,
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "accuracy": metrics["accuracy"],
            "precision_1": metrics["precision_1"],
            "recall_1": metrics["recall_1"],
            "f1_1": metrics["f1_1"],
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "best_iteration": model.get_best_iteration()
        }

        fold_results.append(fold_result)

        # save fold model
        fold_model_path = kfold_dir / f"catboost_fold_{fold}.cbm"
        model.save_model(fold_model_path)

        print(f"AUC       : {metrics['roc_auc']:.4f}")
        print(f"Accuracy  : {metrics['accuracy']:.4f}")
        print(f"Precision : {metrics['precision_1']:.4f}")
        print(f"Recall    : {metrics['recall_1']:.4f}")
        print(f"F1        : {metrics['f1_1']:.4f}")
        print(f"Confusion : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        print(f"Saved     : {fold_model_path}")

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_fold = fold
            best_model_path = fold_model_path

    # 8) Results dataframes
    results_df = pd.DataFrame(fold_results)

    mean_row = results_df.drop(columns=["fold"]).mean(numeric_only=True).to_dict()
    mean_row["fold"] = "mean"

    std_row = results_df.drop(columns=["fold"]).std(numeric_only=True).to_dict()
    std_row["fold"] = "std"

    summary_df = pd.concat(
        [
            results_df,
            pd.DataFrame([mean_row]),
            pd.DataFrame([std_row])
        ],
        ignore_index=True
    )

    # 9) Save results
    results_path = kfold_dir / "kfold_results.csv"
    summary_path = kfold_dir / "kfold_summary.csv"
    best_model_final_path = kfold_dir / "kfold_best_model.cbm"
    best_model_info_path = kfold_dir / "kfold_best_model_info.json"

    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    best_model = CatBoostClassifier()
    best_model.load_model(best_model_path)
    best_model.save_model(best_model_final_path)

    best_model_info = {
        "best_fold": int(best_fold),
        "best_auc": float(best_auc),
        "best_model_path_original": str(best_model_path),
        "best_model_path_final": str(best_model_final_path),
        "threshold": threshold,
        "categorical_features": cat_features,
        "class_weights": [float(w) for w in class_weights]
    }

    with open(best_model_info_path, "w", encoding="utf-8") as f:
        json.dump(best_model_info, f, ensure_ascii=False, indent=4)

    # 10) Print summaries
    print(f"\n{'='*80}")
    print("K-FOLD RESULTS")
    print(results_df)

    print("\nMEAN METRICS")
    print(pd.DataFrame([mean_row]))

    print("\nSTD METRICS")
    print(pd.DataFrame([std_row]))

    print("\nBEST FOLD INFO")
    print(f"Best fold by AUC : {best_fold}")
    print(f"Best AUC         : {best_auc:.6f}")
    print(f"Saved best model : {best_model_final_path}")

    print("\nSAVED FILES")
    print("Fold models dir  :", kfold_dir)
    print("Results CSV      :", results_path)
    print("Summary CSV      :", summary_path)
    print("Best model info  :", best_model_info_path)


if __name__ == "__main__":
    main()