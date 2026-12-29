from backend.app.agents.pipeline_graph import app_graph

result = app_graph.invoke({
    "image_path": "backend/app/datasets/specialist_agent/tumor_mri/test/meningioma/Te-aug-me_1.jpg"
})

print("\n========== AUDIT DEBUG ==========")
print("Available keys:", result.keys())
print("Audit exists:", "specialist_clinical_report" in result)
print("Audit data:", result.get("specialist_clinical_report"))
print("Evaluation status:", result.get("evaluation_status"))
print("Evaluation error:", result.get("evaluation_error"))
