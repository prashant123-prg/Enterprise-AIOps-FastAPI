from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

RAW_DATA_PATH = DATA_DIR / "aiops_enterprise_dataset.csv"
CLEAN_DATA_PATH = DATA_DIR / "cleaned_dataset.csv"

TARGET_COLUMNS = [
    "incident_type",
    "is_anomaly",
    "incident_severity",
    "incident_next_30m",
]

IDENTIFIER_COLUMNS = ["record_id", "server_id"]
