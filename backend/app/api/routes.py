import io
import os
import tempfile

import torch
from PIL import Image
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from torchvision import transforms
from pathlib import Path
import json

from backend.app.api.schemas import UploadResponse, MergeResponse
from backend.app.core.config import UPLOAD_DIR
from backend.app.utils.io import save_upload
from backend.app.services.preprocess import (
    load_preprocess_image,
    get_image_info,
    preprocess_image_for_model,
    get_image_metadata,
)
from backend.app.services.merge_service import save_upload_temp, run_merge_from_path
from backend.app.agents.region_agent.region_model import RegionClassifier
from backend.app.agents.region_agent.region_config import RegionConfig
from backend.app.agents.modality_agent.modality_model import ModalityClassifier
from backend.app.agents.modality_agent.modality_config import ModalityConfig
from backend.app.agents.pipeline_graph import app_graph
from backend.app.agents.specialist_agent.specialist_infer import SpecialistAgent
from backend.app.models.feedback import FeedbackInput
from backend.app.models.report import FinalReport
from backend.app.services.feedback_store import save_feedback, save_final_report
from backend.app.services.final_report import build_final_report_text

router = APIRouter()

region_cfg = RegionConfig()
region_cfg.model_path = "backend/app/agents/region_agent/region_classifier_agent.pth"
region_model = RegionClassifier(num_classes=region_cfg.num_classes, pretrained=False)
region_model.load_state_dict(torch.load(region_cfg.model_path, map_location="cpu"))
region_model.eval()

modality_cfg = ModalityConfig()
modality_cfg.model_path = "backend/app/agents/modality_agent/modality_classifier_agent.pth"
modality_model = ModalityClassifier(num_classes=modality_cfg.num_classes, pretrained=False)
modality_model.load_state_dict(torch.load(modality_cfg.model_path, map_location="cpu"))
modality_model.eval()

specialist = SpecialistAgent()

@router.get("/health")
def health():
    return {"status": "ok"}

@router.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    allowed = [".png", ".jpg", ".jpeg", ".dcm", ".nii", ".nii.gz"]
    name = file.filename.lower()
    if not any(name.endswith(ext) for ext in allowed):
        raise HTTPException(status_code=400, detail="Unsupported file type")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    saved_path = save_upload(content, file.filename, UPLOAD_DIR)
    return UploadResponse(
        success=True,
        filename=file.filename,
        saved_path=saved_path,
        size_bytes=len(content),
    )

@router.get("/preprocess")
def preprocess_file(filename: str):
    file_path = UPLOAD_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    tensor = load_preprocess_image(str(file_path))
    info = get_image_info(str(file_path))
    return {"info": info, "tensor_shape": list(tensor.shape)}

@router.post("/merge/predict", response_model=MergeResponse)
async def merge_predict(file: UploadFile = File(...)):
    try:
        temp_path = await save_upload_temp(file)
        result = run_merge_from_path(temp_path)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict/region")
async def predict_region_upload(file: UploadFile = File(...)):
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty file")

        image = Image.open(io.BytesIO(content)).convert("RGB")
        tfm = transforms.Compose([
            transforms.Resize((region_cfg.image_size, region_cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        tensor = tfm(image).unsqueeze(0)

        with torch.no_grad():
            output = region_model(tensor)
            prediction = output.argmax(dim=1).item()
            confidence = torch.softmax(output, dim=1)[0][prediction].item()

        return {
            "region": region_cfg.class_names[prediction],
            "class_index": prediction,
            "confidence": round(confidence, 4),
            "filename": file.filename,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict/modality")
async def predict_modality_upload(file: UploadFile = File(...)):
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty file")

        image = Image.open(io.BytesIO(content)).convert("RGB")
        tfm = transforms.Compose([
            transforms.Resize((modality_cfg.image_size, modality_cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        tensor = tfm(image).unsqueeze(0)

        with torch.no_grad():
            output = modality_model(tensor)
            prediction = output.argmax(dim=1).item()
            confidence = torch.softmax(output, dim=1)[0][prediction].item()

        return {
            "modality": modality_cfg.class_names[prediction],
            "class_index": prediction,
            "confidence": round(confidence, 4),
            "filename": file.filename,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict/specialist")
async def predict_specialist(file: UploadFile = File(...)):
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty file")

        image = Image.open(io.BytesIO(content)).convert("RGB")

        tfm_region = transforms.Compose([
            transforms.Resize((region_cfg.image_size, region_cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        tensor_region = tfm_region(image).unsqueeze(0)

        with torch.no_grad():
            region_output = region_model(tensor_region)
            region_idx = region_output.argmax(dim=1).item()
            region_name = region_cfg.class_names[region_idx]

        tfm_modality = transforms.Compose([
            transforms.Resize((modality_cfg.image_size, modality_cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        tensor_modality = tfm_modality(image).unsqueeze(0)

        with torch.no_grad():
            modality_output = modality_model(tensor_modality)
            modality_idx = modality_output.argmax(dim=1).item()
            modality_name = modality_cfg.class_names[modality_idx]

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            tensor_specialist = preprocess_image_for_model(tmp_path)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            tensor_specialist = tensor_specialist.to(device)
            state = specialist.predict(tensor_specialist, region_name, modality_name)
        finally:
            os.remove(tmp_path)

        return {
            "region": region_name,
            "region_index": region_idx,
            "modality": modality_name,
            "modality_index": modality_idx,
            "pneumonia": state.pneumonia_prediction,
            "covid": state.covid_prediction,
            "stroke": state.stroke_prediction,
            "tumor": state.tumor_prediction,
            "filename": file.filename,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict/full")
async def predict_full(file: UploadFile = File(...)):
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty file")

        saved_path = save_upload(content, file.filename, UPLOAD_DIR)
        image_tensor = preprocess_image_for_model(saved_path)
        image_info = get_image_metadata(saved_path)

        initial_state = {
            "image_path": saved_path,
            "image_tensor": image_tensor,
            "image_info": image_info,
            "filename": file.filename,
        }

        result = app_graph.invoke(initial_state)
        result["image_path"] = str(saved_path)
        result["filename"] = file.filename
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict/audit")
async def predict_audit(file: UploadFile = File(...)):
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty file")

        saved_path = save_upload(content, file.filename, UPLOAD_DIR)
        image_tensor = preprocess_image_for_model(saved_path)
        image_info = get_image_metadata(saved_path)

        initial_state = {
            "image_path": saved_path,
            "image_tensor": image_tensor,
            "image_info": image_info,
            "filename": file.filename,
        }

        result = app_graph.invoke(initial_state)
        return {
            "diagnostic_report": result.get("diagnostic_report") or result.get("report"),
            "explanation": result.get("explanation"),
            "audit": result.get("specialist_clinical_report") or result.get("final_evaluation", {}).get("audit"),
            "evaluation_status": result.get("evaluation_status", "unknown"),
            "filename": file.filename,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/report/finalize")
async def finalize_report(payload: FinalReport):
    try:
        final_text = build_final_report_text(
            payload.draft_report,
            payload.edited_report_text,
        )
        result = payload.model_dump()
        result["final_report_text"] = final_text
        save_final_report(result)
        return {
            "status": "success",
            "final_report_text": final_text,
            "saved_record": result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/feedback")
async def submit_feedback(payload: FeedbackInput):
    try:
        save_feedback(payload.model_dump())
        return {"status": "success", "message": "Feedback saved"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
STATE_PATH = Path("output/retrain_status.json")
@router.get("/retrain/status")
def retrain_status():
    if not STATE_PATH.exists():
        return {
            "status": "idle",
            "message": "No retraining yet",
            "updated_at": None
        }
    with STATE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)