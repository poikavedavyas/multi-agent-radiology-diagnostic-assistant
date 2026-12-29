
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.agents.explainability_agent.explainability_pipeline import (
    run_full_explainability,
)


def main():
    image_path = (
        "backend/app/datasets/specialist_agent/"
        "covid_ct/non-covid/Non-COVID-19_275.png"
    )

    if not Path(image_path).exists():
        print(f"Image not found: {image_path}")
        return

    print("Generating Grad-CAM and Score-CAM...")

    result = run_full_explainability(image_path)

    print("\nRegion result:", result["region_result"])
    print("Modality result:", result["modality_result"])
    print("Selected specialist:", result["specialist_result"])

    print("\nExplanation outputs:")

    for key, value in result["explanation"].items():
        if "path" in key:
            print(key, ":", value)

    print("\nGrad-CAM coverage:", result["explanation"]["coverage"])
    print("Score-CAM coverage:", result["explanation"]["scorecam_coverage"])

    print("\nCompleted.")


if __name__ == "__main__":
    main()
