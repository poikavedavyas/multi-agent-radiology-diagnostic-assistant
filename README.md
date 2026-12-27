# Radiology Multi-Agent Project

Stage 1:
- Streamlit file upload
- FastAPI upload endpoint
- File saved locally
- Docker Compose setup

## Run locally
Backend:
uvicorn backend.app.main:app --reload

Frontend:
streamlit run frontend/streamlit_app.py

## Run with Docker
docker compose up --build