import json
from pathlib import Path
from subprocess import run
from datetime import datetime

FEEDBACK_PATH = Path("data/feedback_log.jsonl")
STATE_PATH = Path("output/retrain_status.json")
LOG_PATH = Path("output/retrain_trigger.log")
TRAIN_SCRIPT = Path("notebooks/retrain_specialist_from_feedback.py")

STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

def count_usable_feedback():
    if not FEEDBACK_PATH.exists():
        return 0
    count = 0
    with FEEDBACK_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("diagnosis_accuracy") == "Incorrect" and rec.get("image_path") and rec.get("corrected_diagnosis"):
                count += 1
    return count

def load_state():
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "last_retrain_feedback_count": 0,
        "status": "idle",
        "message": "No retraining yet",
        "updated_at": None
    }

def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")

def append_log(msg):
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} {msg}\n")

current_count = count_usable_feedback()
state = load_state()
last_count = int(state.get("last_retrain_feedback_count", 0))
new_feedback = current_count - last_count

if new_feedback >= 20:
    state["status"] = "running"
    state["message"] = f"Retraining started because {new_feedback} new feedback rows were added."
    state["updated_at"] = datetime.now().isoformat()
    save_state(state)
    append_log(state["message"])

    result = run(["python", str(TRAIN_SCRIPT)], capture_output=True, text=True)

    if result.returncode == 0:
        state["status"] = "success"
        state["message"] = "Retraining completed successfully."
        state["last_retrain_feedback_count"] = current_count
        state["updated_at"] = datetime.now().isoformat()
        save_state(state)
        append_log("Retraining completed successfully.")
    else:
        state["status"] = "failed"
        state["message"] = "Retraining failed."
        state["updated_at"] = datetime.now().isoformat()
        save_state(state)
        append_log("Retraining failed.")
        append_log(result.stderr)
else:
    state["status"] = "idle"
    state["message"] = f"No retraining needed. Only {new_feedback} new feedback rows since last retrain."
    state["updated_at"] = datetime.now().isoformat()
    save_state(state)
    append_log(state["message"])