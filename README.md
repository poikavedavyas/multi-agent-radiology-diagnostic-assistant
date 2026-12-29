# Multi-Agent Radiology Diagnostic System

### An AI-powered medical imaging analysis and diagnostic report generation framework

A multi-agent medical imaging system built using **PyTorch, ResNet-18, LangGraph, FastAPI and Large Language Models**. The system analyses chest X-rays, brain CT scans and brain MRI scans through specialised deep learning models, generates visual explanations using Grad-CAM and Score-CAM, and produces structured diagnostic reports with an AI-powered clinical evaluation workflow.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Supported Medical Imaging Tasks](#supported-medical-imaging-tasks)
- [Multi-Agent Workflow](#multi-agent-workflow)
- [Deep Learning Models](#deep-learning-models)
- [Explainable AI](#explainable-ai)
- [Diagnostic Report Generation](#diagnostic-report-generation)
- [Clinical Evaluation Agent](#clinical-evaluation-agent)
- [Model Evaluation](#model-evaluation)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Project](#running-the-project)
- [Example Workflow](#example-workflow)
- [Future Enhancements](#future-enhancements)

---

## Overview

The Multi-Agent Radiology Diagnostic System is designed to bring together deep learning, computer vision, explainable AI and LLM-based reasoning within a unified medical imaging workflow.

Instead of relying on a single classification model, the system uses multiple specialised agents. Each agent performs a dedicated task, and their outputs are coordinated through a LangGraph state-based workflow.

The system first identifies the anatomical region and imaging modality. Based on these predictions, it selects the appropriate specialist model to analyse the image.

The resulting prediction is then passed through an explainability module, report generation component and clinical evaluation agent.

### Main objectives

- Automate medical image classification across multiple imaging modalities.
- Build a modular multi-agent architecture for specialised diagnostic tasks.
- Generate visual explanations for deep learning predictions.
- Produce structured diagnostic reports.
- Evaluate diagnostic outputs through an LLM-powered clinical review workflow.
- Support human review and feedback collection.

---

## Key Features

| Feature | Description |
|---|---|
| Multi-agent architecture | Coordinates specialised agents using LangGraph. |
| Region classification | Identifies brain and chest images. |
| Modality classification | Distinguishes CT, MRI and X-ray images. |
| Specialist diagnosis | Uses four dedicated ResNet-18 models. |
| Explainable AI | Generates Grad-CAM and Score-CAM heatmaps. |
| Report generation | Produces structured diagnostic reports. |
| Clinical evaluation | Evaluates predictions and generated reports. |
| Confidence assessment | Includes model confidence in diagnostic outputs. |
| Human-in-the-loop | Supports review and feedback collection. |
| API integration | Provides backend prediction functionality through FastAPI. |

---

## System Architecture

The system follows a modular, state-based multi-agent architecture implemented using LangGraph.

### High-level architecture

```mermaid
flowchart TD
    A["Medical Image Input"] --> B["Image Preprocessing"]

    B --> C["Region Classification Agent"]
    B --> D["Modality Classification Agent"]

    C --> E["Routing and State Management"]
    D --> E

    E --> F["Specialist Model Selection"]

    F --> G["Pneumonia Specialist"]
    F --> H["COVID-19 Specialist"]
    F --> I["Stroke Specialist"]
    F --> J["Brain Tumour Specialist"]

    G --> K["Prediction Output"]
    H --> K
    I --> K
    J --> K

    K --> L["Explainability Agent"]
    L --> M["Grad-CAM and Score-CAM"]

    M --> N["Diagnostic Report Generation"]
    N --> O["Clinical Evaluation Agent"]

    O --> P["Final Structured Output"]
    P --> Q["Human Review and Feedback"]
```

### Architecture design

The workflow separates the system into independent agents with clearly defined responsibilities.

- **Preprocessing:** Standardises medical images before inference.
- **Routing:** Determines the anatomical region and imaging modality.
- **Specialist diagnosis:** Performs task-specific image classification.
- **Explainability:** Generates visual explanations of model predictions.
- **Report generation:** Converts diagnostic outputs into structured reports.
- **Clinical evaluation:** Reviews the generated diagnostic information.

LangGraph manages the execution flow and shared state between these components.

---

## Supported Medical Imaging Tasks

The system currently supports three medical imaging modalities and four specialist diagnostic tasks.

<details>
<summary><strong>1. Chest X-ray – Pneumonia Detection</strong></summary>

- Input: Chest X-ray images.
- Model: Pneumonia specialist ResNet-18.
- Classification:
  - Normal
  - Pneumonia
- Output: Predicted class, confidence and visual explanation.

</details>

<details>
<summary><strong>2. Chest CT – COVID-19 Classification</strong></summary>

- Input: Chest CT images.
- Model: COVID-19 specialist ResNet-18.
- Classification:
  - Normal / Non-COVID
  - COVID-19
- Output: Predicted class, confidence and visual explanation.

</details>

<details>
<summary><strong>3. Brain CT – Stroke Classification</strong></summary>

- Input: Brain CT images.
- Model: Stroke specialist ResNet-18.
- Classification:
  - Haemorrhagic stroke
  - Ischaemic stroke
  - Normal
- Output: Predicted class, confidence and visual explanation.

</details>

<details>
<summary><strong>4. Brain MRI – Brain Tumour Classification</strong></summary>

- Input: Brain MRI images.
- Model: Brain tumour specialist ResNet-18.
- Classification:
  - Glioma
  - Meningioma
  - No tumour
  - Pituitary tumour
- Output: Predicted class, confidence and visual explanation.

</details>

---

## Multi-Agent Workflow

### 1. Image Preprocessing Agent

The input image is processed into a standardised format before being passed to the classification models.

Processing steps include:

1. Image loading.
2. RGB conversion.
3. Resizing to 224 × 224 pixels.
4. Conversion into PyTorch tensors.
5. ImageNet mean and standard deviation normalisation.

This ensures consistent input formatting across the classification pipeline.

### 2. Region Classification Agent

The region classifier identifies the anatomical region represented in the input image.

**Classes:**
- Brain
- Chest

Architecture: ResNet-18.

The output contains the predicted anatomical region, class index and prediction confidence.

### 3. Modality Classification Agent

The modality classifier determines the type of medical imaging input.

**Classes:**
- CT scan
- MRI
- X-ray

Architecture: ResNet-18.

The region and modality classifiers operate as parallel routing components. Their predictions are combined to determine the appropriate specialist model.

### 4. Specialist Diagnostic Agent

The specialist agent selects the corresponding classification model based on the region and modality predictions.

It supports four independent diagnostic models:

- Pneumonia classification.
- COVID-19 classification.
- Stroke classification.
- Brain tumour classification.

Each specialist produces class probabilities, a predicted label and confidence information.

### 5. Explainability Agent

The explainability agent generates visual explanations for the selected specialist model using Grad-CAM and Score-CAM.

The resulting heatmaps and overlays are stored for inspection and inclusion in the diagnostic workflow.

### 6. Report Generation Agent

The report generation component combines the classification results and supporting information to produce a structured diagnostic report.

### 7. Clinical Evaluation Agent

The clinical evaluation agent analyses the diagnostic prediction, generated report and explainability information. It produces a structured evaluation and review recommendation.

---

## Deep Learning Models

All six classification models are based on the ResNet-18 architecture.

| Model | Architecture | Output classes |
|---|---|---|
| Region Classifier | ResNet-18 | 2 |
| Modality Classifier | ResNet-18 | 3 |
| Pneumonia Specialist | ResNet-18 | 2 |
| COVID-19 Specialist | ResNet-18 | 2 |
| Stroke Specialist | ResNet-18 | 3 |
| Brain Tumour Specialist | ResNet-18 | 4 |

### Why ResNet-18?

ResNet-18 provides a relatively lightweight convolutional neural network architecture with residual connections.

It is suitable for building multiple independent classification models while maintaining a consistent model architecture throughout the system.

The specialist models are independently trained for their respective classification tasks.

---

## Explainable AI

An important component of the system is the explainability agent.

It integrates two visual explanation techniques:

### Grad-CAM

Gradient-weighted Class Activation Mapping uses gradients flowing into a convolutional layer to generate a class-specific localisation map.

It highlights image regions that contribute to the selected model prediction.

### Score-CAM

Score-Weighted Class Activation Mapping uses activation maps and model prediction scores to construct visual explanations.

It generates activation maps by evaluating the model response to masked image inputs.

### Grad-CAM vs Score-CAM

| Aspect | Grad-CAM | Score-CAM |
|---|---|---|
| Approach | Gradient-based | Activation and score-based |
| Uses gradients | Yes | No |
| Visual output | Heatmap | Heatmap |
| Main purpose | Class-specific visual explanation | Class-specific visual explanation |

### Generated outputs

For each explanation, the system generates:

- Grad-CAM heatmap.
- Grad-CAM overlay.
- Score-CAM heatmap.
- Score-CAM overlay.
- Explanation metadata in JSON format.

Example output structure:

```text
outputs/
│
├── sample_heatmap.png
├── sample_overlay.png
├── sample_scorecam_heatmap.png
├── sample_scorecam_overlay.png
└── sample_explanation.json
```

The explanation metadata contains information such as:

- Predicted class.
- Predicted class index.
- Prediction confidence.
- Activation coverage.
- Mean activation.
- Region and modality predictions.
- Specialist model output.
- Explanation output paths.

The system also includes quantitative heatmap analysis using activation coverage, mean activation, Dice and IoU overlap calculations.

---

## Diagnostic Report Generation

The report generation component combines information from different agents to create structured diagnostic outputs.

Information used includes:

- Anatomical region.
- Imaging modality.
- Specialist model prediction.
- Classification confidence.
- Explainability results.
- Diagnostic information.

The report generation workflow is designed to provide an organised representation of the model's findings.

---

## Clinical Evaluation Agent

The project includes an LLM-powered clinical evaluation component that reviews the generated diagnostic output.

It uses a structured evaluation workflow with Pydantic schemas to organise the results.

### Evaluation components

**1. Heatmap verification**

Evaluates explanation-related properties such as:

- Coverage score.
- Overlap score.
- Feature relevance.
- Anatomical alignment.
- Support for the predicted diagnosis.

**2. Clinical audit**

Produces a structured audit containing:

- Audit steps.
- Trustworthiness score.
- Clinical review recommendation.
- Evaluation summary.
- Final verdict.

### Evaluation verdicts

| Verdict | Meaning |
|---|---|
| TRUST | Output is recommended for acceptance within the evaluation workflow. |
| REVIEW | Additional human review is recommended. |
| REJECT | Output is not recommended for acceptance. |

### LLM integration

The evaluation workflow integrates Groq-hosted language models, including:

- Llama 4 Scout for vision-based evaluation.
- Llama 3.3 as a text-based fallback.

Pydantic schemas are used to structure the evaluation outputs.

### Human-in-the-loop feedback

The system also includes a feedback workflow for collecting human review information.

This supports:

- Review of generated predictions.
- Feedback collection.
- Storage of feedback records.
- Experimental feedback-based model improvement.

---

## Model Evaluation

The project includes quantitative evaluation of the region and modality classification models using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Class-wise classification reports.

### Region Classifier Results

<details open>
<summary><strong>Evaluation results</strong></summary>

| Metric | Result |
|---|---:|
| Total images evaluated | 19,648 |
| Accuracy | 99.97% |
| Macro precision | 99.96% |
| Macro recall | 99.98% |
| Macro F1-score | 99.97% |

**Class-wise results**

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Brain | 99.99% | 99.97% | 99.98% |
| Chest | 99.93% | 99.98% | 99.96% |

**Confusion matrix**

```text
[[13796     4]
 [    1  5847]]
```

</details>

### Modality Classifier Results

<details open>
<summary><strong>Evaluation results</strong></summary>

| Metric | Result |
|---|---:|
| Total images evaluated | 25,979 |
| Accuracy | 99.86% |
| Macro precision | 99.84% |
| Macro recall | 99.88% |
| Macro F1-score | 99.86% |

**Class-wise results**

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| CT scan | 99.94% | 99.82% | 99.88% |
| MRI | 99.66% | 99.83% | 99.75% |
| X-ray | 99.93% | 100.00% | 99.97% |

**Confusion matrix**

```text
[[13085    24     0]
 [    8  7094     4]
 [    0     0  5764]]
```

</details>

### Evaluation tools

The evaluation pipeline uses Python, PyTorch, NumPy and scikit-learn to calculate classification metrics and generate confusion matrices.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Computer vision | Torchvision, PIL, NumPy |
| Model architecture | ResNet-18 |
| Multi-agent orchestration | LangGraph |
| Explainable AI | Grad-CAM, Score-CAM |
| LLM integration | Groq API, Llama models |
| Structured validation | Pydantic |
| Backend | FastAPI |
| Frontend / review interface | Streamlit |
| Evaluation | scikit-learn |
| Version control | Git, GitHub |

---

## Project Structure

The project is organised into separate modules for agents, model inference, datasets, graph orchestration, services and testing.

```text
radiology-multi-agent/
│
├── backend/
│   └── app/
│       ├── agents/
│       │   ├── region_agent/
│       │   ├── modality_agent/
│       │   ├── specialist_agent/
│       │   ├── explainability_agent/
│       │   ├── report_agent/
│       │   └── evaluation_agent/
│       │
│       ├── graph/
│       │   ├── nodes/
│       │   ├── state.py
│       │   └── run_graph_demo.py
│       │
│       ├── datasets/
│       │   └── specialist_agent/
│       │       ├── pneumonia/
│       │       ├── covid_ct/
│       │       ├── stroke_ct/
│       │       └── tumor_mri/
│       │
│       └── services/
│
├── frontend/
│
├── testing/
│
├── notebooks/
│
├── data/
│
├── output/
│
├── README.md
└── requirements.txt
```

---

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd radiology-multi-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the appropriate backend configuration directory.

```env
GROQ_API_KEY=your_groq_api_key
```

The Groq API key is used by the LLM-based report and evaluation components.

---

## Running the Project

### Run the LangGraph demonstration

From the project root:

```bash
python -m backend.app.graph.run_graph_demo
```

This executes the graph demonstration workflow.

### Run the FastAPI backend

Start the backend using the project's FastAPI application entry point:

```bash
uvicorn backend.app.main:app --reload
```

The FastAPI application exposes the prediction workflow through its configured API routes.

The full prediction endpoint is:

```text
POST /predict/full
```

### Run the frontend

The project includes a Streamlit-based review interface for interacting with diagnostic outputs and reviewing results.

Run the Streamlit application using its corresponding frontend entry point:

```bash
streamlit run frontend/app.py
```

---

## Example Workflow

A typical execution follows these stages:

**Input:** A medical image.

**Step 1 – Preprocessing**

The image is loaded, resized and normalised.

**Step 2 – Region classification**

The region classifier predicts whether the image represents the brain or chest.

**Step 3 – Modality classification**

The modality classifier predicts CT, MRI or X-ray.

**Step 4 – Specialist selection**

The system selects the corresponding specialist model.

**Step 5 – Diagnostic classification**

The specialist model generates a predicted class and class probabilities.

**Step 6 – Explainability**

Grad-CAM and Score-CAM generate visual explanations.

**Step 7 – Report generation**

The prediction and associated information are assembled into a structured report.

**Step 8 – Clinical evaluation**

The evaluation agent produces a structured audit and a TRUST, REVIEW or REJECT recommendation.

**Final output:** A structured diagnostic result containing classification information, confidence, visual explanations, report information and evaluation results.

---

## Future Enhancements

Potential directions for extending the framework include:

- Improving independent evaluation across all specialist models.
- Incorporating expert-annotated segmentation masks for localisation evaluation.
- Adding more medical imaging modalities and diagnostic categories.
- Integrating retrieval-augmented generation for medical knowledge support.
- Enhancing human-in-the-loop feedback and model improvement.
- Improving explanation faithfulness and stability evaluation.
- Deploying the complete system as a scalable cloud application.

---

## Project Significance

This project combines multiple areas of modern AI engineering into one integrated application:

- Deep learning and medical image classification.
- Computer vision and transfer learning.
- Multi-agent systems and workflow orchestration.
- Large Language Model integration.
- Explainable Artificial Intelligence.
- Structured evaluation and human-in-the-loop workflows.
- Backend API development and application integration.

The framework demonstrates how specialised AI components can be coordinated into a modular end-to-end medical imaging analysis system.

---

**Disclaimer:** This project is developed for educational and research purposes. Its outputs are not a substitute for professional medical diagnosis or clinical decision-making.
