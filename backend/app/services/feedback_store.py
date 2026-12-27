import json
from pathlib import Path
from datetime import datetime

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

FEEDBACK_LOG = DATA_DIR / "feedback_log.jsonl"
FINAL_REPORT_LOG = DATA_DIR / "final_reports.jsonl"

def append_jsonl(path: Path, record: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def save_feedback(record: dict):
    record = dict(record)
    record["timestamp"] = record.get("timestamp") or datetime.utcnow().isoformat()
    append_jsonl(FEEDBACK_LOG, record)

def save_final_report(record: dict):
    record = dict(record)
    record["timestamp"] = record.get("timestamp") or datetime.utcnow().isoformat()
    append_jsonl(FINAL_REPORT_LOG, record)