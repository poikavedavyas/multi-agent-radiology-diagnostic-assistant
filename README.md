# Multi-Agent Radiology Diagnostic System

An AI-powered multi-agent framework for medical image analysis, diagnostic prediction, explainability, and automated radiology report generation.

## 1. Project Overview

The **Multi-Agent Radiology Diagnostic System** is designed to assist radiological image analysis through a coordinated workflow of specialized AI agents.

The system processes medical images, identifies their anatomical region and imaging modality through parallel classification agents, selects an appropriate specialist deep learning model, generates visual explanations, and produces a diagnostic report.

A senior radiologist evaluation agent reviews the generated results and provides an additional assessment of the diagnostic output and its supporting evidence.

The project uses **LangGraph** to coordinate the agents and manage the diagnostic workflow.

> This is an academic and research-oriented project. It is not intended to replace professional medical diagnosis or clinical decision-making.

## 2. Key Features

- **Automated Image Preprocessing:** Standardizes input medical images before model inference.
- **Parallel Classification:** Anatomical region and imaging modality are identified independently and in parallel.
- **Intelligent Model Routing:** Combines region and modality predictions to select the appropriate specialist model.
- **Specialist Diagnostic Models:** Uses task-specific deep learning models for diagnostic classification.
- **Explainable AI:** Generates Grad-CAM visualizations to highlight image regions influencing model predictions.
- **Automated Report Generation:** Produces structured diagnostic reports.
- **Senior Radiologist Evaluation:** Uses an LLM-based evaluation agent to assess generated reports and supporting evidence.
- **Quantitative Explainability Metrics:** Calculates Dice coefficient and Intersection over Union (IoU) as exploratory overlap measurements.
- **Evaluation Fallback:** Supports text-based evaluation when vision-based evaluation is unavailable.

## 3. System Architecture

The system follows a multi-agent architecture in which specialized agents perform different tasks.

### Workflow

```text
                 Input Medical Image
                          |
                          v
                 Image Preprocessing
                          |
                          v
              +-----------+-----------+
              |                       |
              v                       v
       Region Classifier      Modality Classifier
              |                       |
              v                       v
       Anatomical Region       Imaging Modality
              |                       |
              +-----------+-----------+
                          |
                          v
                Specialist Model
                    Selection
                          |
                          v
                Diagnostic Prediction
                          |
                          v
                Explainability Agent
                    (Grad-CAM)
                          |
                          v
                 Report Generation
                          |
                          v
             Senior Radiologist Evaluator
                          |
                          v
                 Final Diagnostic Output
```

### Routing Logic

The region and modality classifiers operate independently in parallel after preprocessing.

Their predictions are combined to determine the appropriate specialist model.

For example:

- Brain + MRI → Brain tumour specialist model.
- Brain + CT → Stroke specialist model.
- Chest + X-ray → Appropriate chest specialist model.

The routing mechanism ensures that the diagnostic image is processed by a model suitable for its predicted anatomical region and imaging modality.

## 4. Agents and Responsibilities

| Agent | Responsibility |
|---|---|
| Preprocessing Agent | Prepares and standardizes medical images. |
| Region Classification Agent | Identifies the anatomical region. |
| Modality Classification Agent | Identifies the imaging modality. |
| Specialist Agent | Performs task-specific diagnostic classification. |
| Explainability Agent | Generates Grad-CAM visualizations. |
| Report Generation Agent | Produces structured diagnostic reports. |
| Evaluation Agent | Reviews diagnostic output and supporting evidence. |

The agents are coordinated using LangGraph.

## 5. Deep Learning Models

The project uses ResNet-18-based specialist classification models.

The specialist diagnostic tasks include:

- Pneumonia classification
- COVID-19 classification
- Ischemic stroke classification
- Hemorrhagic stroke classification
- Brain tumour classification

The brain tumour classification model covers:

- Glioma
- Meningioma
- Pituitary tumour
- No tumour

The stroke diagnostic tasks cover ischemic and hemorrhagic stroke. The exact number of output classes depends on the implementation of the stroke specialist model.

The specialist models are selected based on the combined outputs of the region and modality classification agents.

## 6. Explainable AI

Grad-CAM is used to generate visual explanations for specialist model predictions.

The explainability component produces:

- Raw activation heatmaps
- Heatmap overlays on original medical images
- Quantitative measurements describing activation coverage and overlap

These visualizations help inspect which image regions influenced a model's prediction.

### Quantitative Evaluation

Two overlap metrics are implemented:

**Dice Coefficient**

Measures the overlap between two binary masks.

**Intersection over Union (IoU)**

Measures the ratio of intersection to union between two binary masks.

For the brain tumour MRI classification dataset, ground-truth tumour segmentation masks are not available in the current evaluation setup. Therefore, intensity-derived image regions are used as approximate reference masks.

Consequently, these Dice and IoU values are exploratory intensity-based overlap proxies, not validated tumour segmentation accuracy measurements.

## 7. Senior Radiologist Evaluation

An LLM-based evaluation agent performs an additional assessment of the diagnostic output.

Its responsibilities include:

- Reviewing the generated diagnostic report.
- Assessing explainability output when image evidence is available.
- Evaluating consistency of the generated information.
- Producing a structured audit report.
- Assigning an evaluation verdict.

The verdict categories are:

| Verdict | Meaning |
|---|---|
| TRUST | The generated output passes the evaluator's checks. |
| REVIEW | Further human review is recommended. |
| REJECT | The output should not be accepted without further investigation. |

The evaluation agent uses a vision-capable model when the original image and heatmap are available, with a text-based fallback when vision evaluation fails.

LLM-generated scores and verdicts are supplementary assessments. They are not substitutes for clinical validation or radiologist approval.

## 8. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Model Architecture | ResNet-18 |
| Multi-Agent Orchestration | LangGraph |
| Explainable AI | Grad-CAM, Score-CAM |
| Image Processing | OpenCV, NumPy |
| LLM Integration | Groq API |
| Vision Evaluation | Qwen vision model |
| Text Evaluation Fallback | OpenAI GPT-OSS model |
| Backend | FastAPI |
| Frontend / Interface | Streamlit |

## 9. Evaluation and Reliability

The system incorporates multiple evaluation stages:

- Specialist model prediction confidence.
- Classification performance evaluation.
- Grad-CAM visualization inspection.
- Dice and IoU overlap measurements.
- Structured LLM-based report evaluation.
- Error handling and fallback evaluation.

Model confidence should not be interpreted as diagnostic correctness. Similarly, successful LLM evaluation does not establish clinical reliability.

Further validation using independent datasets, expert annotations, and qualified radiologist review is required before any clinical application.

## 10. Current Limitations

- The system is an academic prototype and has not been clinically validated.
- Model performance depends on the datasets used for training and testing.
- Ground-truth segmentation annotations are not available for every diagnostic task.
- Dice and IoU measurements for tumour MRI currently use intensity-derived proxy masks.
- Grad-CAM visualizations provide approximate explanations and do not establish precise lesion boundaries.
- LLM-generated evaluations may contain errors or hallucinations.
- Human expert review remains essential.

## 11. Future Improvements

- Introduce deterministic safety checks and confidence-based review policies.
- Improve validation across independent medical imaging datasets.
- Incorporate ground-truth segmentation annotations where available.
- Expand specialist model evaluation using per-class metrics and confusion matrices.
- Improve human-in-the-loop feedback and review mechanisms.
- Strengthen report validation and error handling.
- Explore additional explainability techniques.

## 12. Project Objective

The primary objective is to explore how multiple specialized AI agents, deep learning models, explainable AI techniques, and large language models can work together to create a structured medical image analysis and report-generation workflow.

The project demonstrates a modular approach to integrating computer vision, multi-agent orchestration, and LLM-based evaluation in medical imaging research.

---

**Disclaimer:** This project is intended for educational and research purposes only. It must not be used as a standalone medical diagnostic system or as a replacement for qualified healthcare professionals.
