from pydantic import BaseModel

class UploadResponse(BaseModel):
    success: bool
    filename: str
    saved_path: str
    size_bytes: int

class MergeResponse(BaseModel):
    region: dict
    modality: dict
    final_label: str
    status: str
    explanation: str