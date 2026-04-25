from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Raw data file
RAW_DATA_FILE = RAW_DATA_DIR / "Telco_customer_churn.xlsx"

# Final deployment artifact files
MODEL_FILE = ARTIFACTS_DIR / "final_deployment_model.cbm"
METADATA_FILE = ARTIFACTS_DIR / "final_deployment_metadata.json"
FEATURE_IMPORTANCE_FILE = ARTIFACTS_DIR / "final_deployment_feature_importance.csv"
SCORED_SAMPLE_FILE = ARTIFACTS_DIR / "final_deployment_scored_dataset.csv"

# General settings
TARGET_COL = "churn_value"
RANDOM_STATE = 42

# Risk segmentation bounds
LOW_RISK_MAX = 0.40
MEDIUM_RISK_MAX = 0.60

# Final classification threshold
DEFAULT_THRESHOLD = 0.60