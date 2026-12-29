# Multi-Agent Radiology Diagnostic System

An AI-assisted radiology system that combines deep learning, multi-agent orchestration, explainable AI, and vision-language models to support medical image analysis and clinical report generation.

The system uses specialist deep-learning models to analyse radiology images and generates diagnostic reports with visual explanations and an automated clinical audit.

## Key Features

- **Region Classification:** Identifies whether an image belongs to the chest or brain.
- **Modality Classification:** Identifies X-ray, CT and MRI images.
- **Specialist Models:** Separate ResNet-18 models for pneumonia, COVID-19, stroke and brain tumour classification.
- **Multi-Agent Workflow:** Uses LangGraph to coordinate image analysis, specialist prediction, report generation, explainability and evaluation.
- **Explainable AI:** Generates Grad-CAM and Score-CAM visualizations to inspect model attention.
- **Diagnostic Report Generation:** Produces structured reports containing findings, impressions, clinical context and recommended follow-up.
- **LLM-Based Clinical Audit:** Uses a vision-language model to assess diagnostic plausibility, anatomical alignment, heatmap relevance and report consistency.
- **Quantitative Evaluation:** Calculates exploratory Dice and IoU proxy-overlap metrics.
- **Human-in-the-Loop:** Supports specialist feedback, diagnosis correction and report finalization.
- **PDF Export:** Allows users to download finalized radiology reports.

## System Architecture

The system uses LangGraph to orchestrate a multi-agent diagnostic workflow.

The Region Classification Agent and Modality Classification Agent execute in parallel after image preprocessing. Their outputs are combined and passed to the Specialist Agent, which selects the appropriate deep-learning model.

The selected specialist performs the diagnostic prediction, followed by report generation, explainability and clinical evaluation.

```text
Radiology Image Upload
        |
        v
Image Preprocessing
        |
        +----------------------+
        |                      |
        v                      v
  Region Agent           Modality Agent
        |                      |
        |                      |
        +----------+-----------+
                   |
                   v
            Specialist Agent
                   |
                   v
          Specialist Prediction
                   |
                   v
          Report Generation
                   |
                   v
          Explainability Agent
          (Grad-CAM / Score-CAM)
                   |
                   v
          Evaluation Agent
          (Quantitative + LLM Audit)
                   |
                   v
             Final Output
                   |
                   v
       Human Feedback and
       Report Finalization
```


## Specialist Models

| Specialist | Task |
|---|---|
| Pneumonia | Pneumonia classification from chest X-rays |
| COVID-19 | COVID-19 classification from chest CT images |
| Stroke | Stroke classification from brain CT images |
| Brain Tumour | Brain tumour classification from MRI images |

The specialist models use ResNet-18 architectures.

## Explainability and Evaluation

The explainability module generates:

- Grad-CAM heatmaps and overlays.
- Score-CAM heatmaps and overlays.
- Explanation metadata.

The evaluation module includes two complementary approaches:

**1. Quantitative Evaluation**
- Dice coefficient.
- Intersection over Union (IoU).

These are exploratory proxy-overlap measurements calculated using intensity-derived reference masks. They are not ground-truth segmentation metrics.

**2. Qualitative Evaluation**

A vision-language model evaluates:
- Heatmap coverage.
- Heatmap overlap.
- Feature relevance.
- Anatomical alignment.
- Diagnostic plausibility.
- Clinical consistency.
- Overall report trustworthiness.

The LLM assessment is supplementary and does not replace independent radiologist evaluation or clinical validation.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Model Architecture | ResNet-18 |
| Explainable AI | Grad-CAM, Score-CAM |
| Agent Orchestration | LangGraph |
| Vision-Language Model | Groq API |
| Backend | FastAPI |
| Frontend | Streamlit |
| Image Processing | OpenCV, Pillow |
| Validation | Pydantic |
| PDF Generation | ReportLab |
| Containerization | Docker, Docker Compose |

## Project Structure

```text
radiology-multi-agent/
│
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   │   ├── region_agent/
│   │   │   ├── modality_agent/
│   │   │   ├── specialist_agent/
│   │   │   ├── explainability_agent/
│   │   │   ├── evaluation_agent/
│   │   │   ├── graph_state.py
│   │   │   └── pipeline_graph.py
│   │   │
│   │   ├── api/
│   │   ├── graph/
│   │   │   └── nodes/
│   │   ├── models/
│   │   └── services/
│   │
│   └── requirements.txt
│
├── frontend/
│   └── streamlit_app.py
│
├── notebooks/
│   └── check_and_retrain.py
│
├── testing/
│
├── data/
│
├── docker-compose.yml
├── Dockerfile
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd radiology-multi-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using the environment variable names required by the backend configuration.

Add your Groq API key and other required configuration values.

Do not commit `.env` or API credentials to GitHub.

### 5. Add datasets and model weights

Place the required datasets and trained model checkpoints in the locations expected by the specialist model configurations.

Datasets and model weights are not included in the repository.

## Running Locally

**Start the FastAPI backend:**

```bash
uvicorn backend.app.main:app --reload
```

**Start the Streamlit frontend in another terminal:**

```bash
streamlit run frontend/streamlit_app.py
```

The frontend communicates with the backend through the configured `BACKEND_URL`, which defaults to:

```text
http://127.0.0.1:8000
```

## Running with Docker

```bash
docker compose up --build
```

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /predict/full` | Runs the complete diagnostic workflow |
| `POST /predict/audit` | Runs the audit workflow |
| `POST /feedback` | Saves specialist feedback |
| `POST /report/finalize` | Finalizes a reviewed report |

## Testing

Run the automated tests:

```bash
python -m pytest testing/ -q
```

Some specialist explainability tests require local dataset images. Tests are skipped when their sample images are unavailable.

To run the explainability demonstration manually:

```bash
python testing/test_scorecam.py
```

## Limitations

- Model performance requires further independent evaluation on held-out datasets.
- Dice and IoU currently use intensity-derived proxy masks rather than expert-annotated lesion masks.
- LLM-based clinical audit scores are subjective and may contain errors.
- Feedback-based retraining is an offline proof of concept and is not automatically integrated into live inference.
- Direct DICOM and NIfTI inference is not currently supported by the main image-upload pipeline.
- The system is a research prototype and is not intended for autonomous clinical diagnosis.

## Disclaimer

This project is developed for educational and research purposes. Its predictions and generated reports are AI-assisted outputs and must not be used as a substitute for professional medical diagnosis or radiologist review.

## Author

**Vedavyas S. Poika**  
B.Tech Computer Science and Engineering  
National Institute of Technology Calicut
