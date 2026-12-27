# backend/app/agents/specialist_agent/specialist_model.py

import torch.nn as nn
import torchvision.models as models

# === 1. PNEUMONIA CLASSIFIER (ResNet18) ===
class PneumoniaClassifier(nn.Module):
    """
    ResNet18 + Simple FC Head
    Classes: Normal, Pneumonia
    """
    def __init__(self, num_classes=2):
        super(PneumoniaClassifier, self).__init__()
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Linear(512, num_classes)  # Simple FC head
    
    def forward(self, x):
        return self.model(x)


# === 2. COVID CLASSIFIER (Swin-T) ===
class COVIDClassifier(nn.Module):
    """
    ResNet18 for COVID Classification
    Classes: Normal, COVID
    """
    def __init__(self, num_classes=2):
        super(COVIDClassifier, self).__init__()

        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Linear(512, num_classes)  # 2-class head
    
    def forward(self, x):
        return self.model(x)


# === 3. STROKE CLASSIFIER (timm Swin-T) ===
class StrokeClassifier(nn.Module):
    """
    ResNet18 for Stroke CT Classification
    Classes:Haemorrhagic, Ischemic, Normal
    """
    def __init__(self, num_classes=3):
        super(StrokeClassifier, self).__init__()
        # Use ResNet18 (no timm needed!)
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Linear(512, num_classes)  # 3-class head
    
    def forward(self, x):
        return self.model(x)


# === 4. TUMOR CLASSIFIER (ResNet18) ===
class TumorClassifier(nn.Module):
    """
    ResNet18 256x256 + 4 Head
    Classes: Giloma, Meningioma, pitutary, Tumor
    """
    def __init__(self, num_classes=4):
        super(TumorClassifier, self).__init__()
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Linear(512, num_classes)  # 4 Head
    
    def forward(self, x):
        return self.model(x)


