
import torch
from PIL import Image
from torchvision import transforms

from backend.app.agents.specialist_agent.specialist_model import (
    PneumoniaClassifier,
    COVIDClassifier,
    StrokeClassifier,
    TumorClassifier,
)
from backend.app.agents.specialist_agent.specialist_config import (
    PneumoniaConfig,
    COVIDConfig,
    StrokeConfig,
    TumorConfig,
    SpecialistAgentState,
)


class SpecialistAgent:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.pneumonia_model = PneumoniaClassifier(2).to(self.device)
        self.pneumonia_model.load_state_dict(
            torch.load(
                PneumoniaConfig.model_path,
                map_location=self.device,
            )
        )
        self.pneumonia_model.eval()

        self.covid_model = COVIDClassifier(2).to(self.device)
        self.covid_model.load_state_dict(
            torch.load(
                COVIDConfig.model_path,
                map_location=self.device,
            )
        )
        self.covid_model.eval()

        self.stroke_model = StrokeClassifier(3).to(self.device)
        self.stroke_model.load_state_dict(
            torch.load(
                StrokeConfig.model_path,
                map_location=self.device,
            )
        )
        self.stroke_model.eval()

        self.tumor_model = TumorClassifier(4).to(self.device)
        self.tumor_model.load_state_dict(
            torch.load(
                TumorConfig.model_path,
                map_location=self.device,
            )
        )
        self.tumor_model.eval()

    def _preprocess_image(self, image_path, image_size, grayscale):
        image = Image.open(image_path)

        if grayscale:
            image = image.convert("L")
            image = image.convert("RGB")
        else:
            image = image.convert("RGB")

        preprocessing = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        tensor = preprocessing(image).unsqueeze(0)

        return tensor.to(self.device)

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
            "probabilities": [
                float(x) for x in probs[0].cpu().tolist()
            ],
        }

    def predict(self, image_path, region, modality):
        state = SpecialistAgentState()
        state.region = region
        state.modality = modality

        state.pneumonia_prediction = None
        state.covid_prediction = None
        state.stroke_prediction = None
        state.tumor_prediction = None
        state.selected_model = None

        if region == "chest" and modality == "x-ray":
            model = self.pneumonia_model
            config = PneumoniaConfig
            class_names = PneumoniaConfig.class_names
            grayscale = True
            selected_model = "pneumonia"

        elif region == "chest" and modality == "ct-scan":
            model = self.covid_model
            config = COVIDConfig
            class_names = COVIDConfig.class_names
            grayscale = False
            selected_model = "covid"

        elif region == "brain" and modality == "ct-scan":
            model = self.stroke_model
            config = StrokeConfig
            class_names = StrokeConfig.class_names
            grayscale = True
            selected_model = "stroke"

        elif region == "brain" and modality == "mri":
            model = self.tumor_model
            config = TumorConfig
            class_names = TumorConfig.class_names
            grayscale = True
            selected_model = "tumor"

        else:
            state.selected_model = "none"
            return state

        image_tensor = self._preprocess_image(
            image_path=image_path,
            image_size=config.image_size,
            grayscale=grayscale,
        )

        state.image_tensor = image_tensor
        prediction = self._predict_single(
            model,
            class_names,
            image_tensor,
        )

        if selected_model == "pneumonia":
            state.pneumonia_prediction = prediction
        elif selected_model == "covid":
            state.covid_prediction = prediction
        elif selected_model == "stroke":
            state.stroke_prediction = prediction
        elif selected_model == "tumor":
            state.tumor_prediction = prediction

        state.selected_model = selected_model

        return state
