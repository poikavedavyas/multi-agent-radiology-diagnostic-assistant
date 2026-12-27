# backend/app/agents/specialist_agent/train_pneumonia.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from backend.app.agents.specialist_agent.specialist_model import PneumoniaClassifier
from backend.app.agents.specialist_agent.specialist_config import PneumoniaConfig



def train_pneumonia():
    cfg = PneumoniaConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {device}")
    
    # Preprocessing WITH augmentation
    train_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    # Preprocessing WITHOUT augmentation
    val_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    # Load datasets (from train, val, test folders)
    train_dir = "backend/app/datasets/specialist_agent/pneumonia_xray/train"
    val_dir = "backend/app/datasets/specialist_agent/pneumonia_xray/val"
    test_dir = "backend/app/datasets/specialist_agent/pneumonia_xray/test"
    
    train_set = datasets.ImageFolder(train_dir, transform=train_tfm)
    val_set = datasets.ImageFolder(val_dir, transform=val_tfm)
    test_set = datasets.ImageFolder(test_dir, transform=val_tfm)
    
    print(f"Training dataset size: {len(train_set)}")
    print(f"Validation dataset size: {len(val_set)}")
    print(f"Test dataset size: {len(test_set)}")
    
    # Count classes for class weights
    classes = {'NORMAL': 0, 'PNEUMONIA': 0}
    for _, y in train_set:
        classes['NORMAL' if y == 0 else 'PNEUMONIA'] += 1
    
    print(f"Classes: NORMAL={classes['NORMAL']}, PNEUMONIA={classes['PNEUMONIA']}")
    
    # Model
    model = PneumoniaClassifier(num_classes=cfg.num_classes).to(device)
    
    # UNFREEZE model (fine-tune all layers)
    for param in model.model.parameters():
        param.requires_grad = True
    
    # LOSS WITH CLASS WEIGHTS (fix imbalance)

    class_weights = torch.tensor([
        classes['PNEUMONIA'] / classes['NORMAL'],
        1.0
    ], dtype=torch.float32).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer (lr = 1e-3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Add scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    # DataLoaders
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False, num_workers=2)

    best_val_acc = 0.0
    print(f"\nTraining Pneumonia for {cfg.epochs} epochs...")
    
    for epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        # Training
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()

            out = model(x)
            loss = criterion(out, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(dim=1) == y).sum().item()
            total += y.size(0)
        
        # Update learning rate
        scheduler.step()
        
        train_acc = correct / total
        train_loss = total_loss / total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                
                val_loss += loss.item() * x.size(0)
                val_correct += (out.argmax(dim=1) == y).sum().item()
                val_total += y.size(0)
        
        val_acc = val_correct / val_total
        val_loss = val_loss / val_total
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), cfg.model_path)
            print(f"✓ Saved best model with val_acc={val_acc:.4f}")
        
        print(f"Epoch {epoch+1}/{cfg.epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
    
    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {cfg.model_path}")
    
    # Test on final model
    print(f"\nTesting final model...")
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            test_correct += (out.argmax(dim=1) == y).sum().item()
            test_total += y.size(0)
    
    test_acc = test_correct / test_total
    print(f"Test Accuracy: {test_acc:.4f}")
    
    return model



if __name__ == "__main__":
    train_pneumonia()