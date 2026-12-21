"""Shared paths for the enterprise data platform."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEANED = ROOT / "data" / "cleaned"
CURATED = ROOT / "data" / "curated"
QUARANTINE = ROOT / "data" / "quarantine"
DOCUMENTS = ROOT / "data" / "documents"
EVALUATION = ROOT / "data" / "evaluation"
RESULTS = ROOT / "results"
WAREHOUSE = ROOT / "warehouse"
DB_PATH = WAREHOUSE / "retail.db"

REGIONS = {"华东", "华南", "华北", "华中", "西南", "西北"}
ORDER_STATUSES = {"completed", "cancelled", "processing"}


def ensure_dirs() -> None:
    for d in (CLEANED, CURATED, QUARANTINE, RESULTS, WAREHOUSE):
        d.mkdir(parents=True, exist_ok=True)
