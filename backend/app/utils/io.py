from pathlib import Path
from uuid import uuid4

def save_upload(file_bytes: bytes, original_name: str, upload_dir: Path) -> str:
    safe_name = f"{uuid4().hex}_{Path(original_name).name}"
    save_path = upload_dir / safe_name
    save_path.write_bytes(file_bytes)
    return str(save_path)