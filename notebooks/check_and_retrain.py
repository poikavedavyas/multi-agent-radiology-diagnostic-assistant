
import json
from pathlib import Path
from collections import Counter

FEEDBACK_PATH = Path("data/feedback_log.jsonl")

ALLOWED_CLASSES = {
    "pneumonia": {"normal", "pneumonia"},
    "covid": {"covid", "non-covid"},
    "stroke": {"haemorrhagic", "ischemic", "normal"},
    "tumor": {"glioma", "meningioma", "no_tumor", "pituitary"},
}


def normalize(value):
    if not isinstance(value, str):
        return ""
    return value.strip().lower()


def count_usable_feedback():
    counts = Counter()
    seen_images = set()
    rejected = Counter()

    if not FEEDBACK_PATH.exists():
        return counts, rejected

    with FEEDBACK_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                rejected["invalid_json"] += 1
                continue

            if rec.get("diagnosis_accuracy") != "Incorrect":
                rejected["not_incorrect"] += 1
                continue

            specialist = normalize(rec.get("specialist_model"))
            if specialist not in ALLOWED_CLASSES:
                rejected["missing_or_invalid_specialist"] += 1
                continue

            image_path = rec.get("image_path", "")
            if not image_path:
                rejected["missing_image_path"] += 1
                continue

            image = Path(image_path)
            if not image.is_file():
                rejected["image_not_found"] += 1
                continue

            corrected = normalize(rec.get("corrected_diagnosis"))
            if corrected not in ALLOWED_CLASSES[specialist]:
                rejected["invalid_corrected_diagnosis"] += 1
                continue

            image_key = (specialist, str(image.resolve()))

            if image_key in seen_images:
                rejected["duplicate_image"] += 1
                continue

            seen_images.add(image_key)
            counts[specialist] += 1

    return counts, rejected


if __name__ == "__main__":
    counts, rejected = count_usable_feedback()

    print("\nELIGIBLE FEEDBACK PER SPECIALIST")
    for specialist in ALLOWED_CLASSES:
        print(f"{specialist}: {counts[specialist]}")

    print("\nREJECTED FEEDBACK")
    for reason, count in rejected.items():
        print(f"{reason}: {count}")

    print(f"\nTOTAL ELIGIBLE: {sum(counts.values())}")
