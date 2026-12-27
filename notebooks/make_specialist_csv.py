from pathlib import Path
import pandas as pd

ROOT = Path("backend/app/datasets/specialist_agent")
OUT = Path("data/original_train.csv")

allowed_ext = {".png", ".jpg", ".jpeg", ".dcm", ".nii", ".gz"}

# Change these if you want simpler labels
label_map = {
    "covid_ct": "covid",
    "pneumonia_xray": "pneumonia",
    "stroke_ct": "stroke",
    "tumor_mri": "tumor",
}

rows = []

for class_dir in sorted(ROOT.iterdir()):
    if not class_dir.is_dir():
        continue

    folder_label = class_dir.name.strip().lower()
    label = label_map.get(folder_label, folder_label)

    for img_path in class_dir.rglob("*"):
        if img_path.is_file() and img_path.suffix.lower() in allowed_ext:
            rows.append({
                "image_path": str(img_path.resolve()),
                "label": label,
            })

df = pd.DataFrame(rows).sort_values(["label", "image_path"]).reset_index(drop=True)
df.to_csv(OUT, index=False)
print(f"Saved {len(df)} rows to {OUT}")