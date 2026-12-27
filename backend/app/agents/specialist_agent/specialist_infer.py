import torch
from backend.app.agents.specialist_agent.specialist_model import (
    PneumoniaClassifier, COVIDClassifier, StrokeClassifier, TumorClassifier
)
from backend.app.agents.specialist_agent.specialist_config import (
    PneumoniaConfig, COVIDConfig, StrokeConfig, TumorConfig, SpecialistAgentState
)


class SpecialistAgent:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.pneumonia_model = PneumoniaClassifier(2).to(self.device)
        self.pneumonia_model.load_state_dict(
            torch.load("backend/app/agents/specialist_agent/pneumonia_classifier.pth", map_location=self.device)
        )
        self.pneumonia_model.eval()

        self.covid_model = COVIDClassifier(2).to(self.device)
        self.covid_model.load_state_dict(
            torch.load("backend/app/agents/specialist_agent/covid_classifier.pth", map_location=self.device)
        )
        self.covid_model.eval()

        self.stroke_model = StrokeClassifier(3).to(self.device)
        self.stroke_model.load_state_dict(
            torch.load("backend/app/agents/specialist_agent/stroke_classifier.pth", map_location=self.device)
        )
        self.stroke_model.eval()

        self.tumor_model = TumorClassifier(4).to(self.device)
        self.tumor_model.load_state_dict(
            torch.load("backend/app/agents/specialist_agent/tumor_classifier.pth", map_location=self.device)
        )
        self.tumor_model.eval()

    def _predict_single(self, model, class_names, image_tensor):
        with torch.no_grad():
            logits = model(image_tensor)
            probs = torch.softmax(logits, dim=1)
            pred_idx = int(torch.argmax(probs, dim=1).item())
            confidence = float(probs[0, pred_idx].item())

        return {
            "label": class_names[pred_idx],
            "confidence": round(confidence, 4),
            "predicted_index": pred_idx,
            "probabilities": [float(x) for x in probs[0].cpu().tolist()],
        }

    def predict(self, image_tensor, region, modality):
        state = SpecialistAgentState()
        state.region = region
        state.modality = modality
        state.image_tensor = image_tensor.to(self.device)

        state.pneumonia_prediction = None
        state.covid_prediction = None
        state.stroke_prediction = None
        state.tumor_prediction = None
        state.selected_model = None

        if region == "chest" and modality == "x-ray":
            state.pneumonia_prediction = self._predict_single(
                self.pneumonia_model,
                PneumoniaConfig.class_names,
                state.image_tensor,
            )
            state.selected_model = "pneumonia"

        elif region == "chest" and modality == "mri":
            state.covid_prediction = self._predict_single(
                self.covid_model,
                COVIDConfig.class_names,
                state.image_tensor,
            )
            state.selected_model = "covid"

        elif region == "brain" and modality == "ct-scan":
            state.stroke_prediction = self._predict_single(
                self.stroke_model,
                StrokeConfig.class_names,
                state.image_tensor,
            )
            state.selected_model = "stroke"

        elif region == "brain" and modality == "mri":
            state.tumor_prediction = self._predict_single(
                self.tumor_model,
                TumorConfig.class_names,
                state.image_tensor,
            )
            state.selected_model = "tumor"

        else:
            state.selected_model = "none"

        return state