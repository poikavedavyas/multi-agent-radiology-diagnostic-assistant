
import json
from pathlib import Path
import subprocess

OUTPUT_DIR = Path(
    "backend/app/agents/explainability_agent/outputs"
)

# Find one existing pneumonia example
selected = None

for file in OUTPUT_DIR.glob("*_explanation.json"):
    try:
        data = json.loads(file.read_text())
        if "pneumonia" in json.dumps(data).lower():
            selected = (file, data)
            break
    except Exception:
        continue

if selected is None:
    print("No pneumonia explanation found in existing outputs.")
    print("Try another specialist example.")
    raise SystemExit

json_file, data = selected
prefix = json_file.name.replace("_explanation.json", "")

heatmap = OUTPUT_DIR / f"{prefix}_heatmap.png"
overlay = OUTPUT_DIR / f"{prefix}_overlay.png"

print("\nSelected example:", prefix)
print("\nExplanation metadata:")
print(json.dumps(data, indent=2))

files = [p for p in [heatmap, overlay] if p.exists()]

if not files:
    print("\nNo corresponding heatmap or overlay found.")
    raise SystemExit

print("\nOpening:")
for file in files:
    print(file)

subprocess.run(["open", *map(str, files)])
