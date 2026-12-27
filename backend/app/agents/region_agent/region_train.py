import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from pathlib import Path
import numpy as np

from torch.amp import autocast, GradScaler  # Use torch.amp for mixed precision (CPU/MPS compatible)



from backend.app.agents.region_agent.region_model import RegionClassifier
from backend.app.agents.region_agent.region_config import RegionConfig




def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0


    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        
        # Mixed precision: Only if CUDA is available
        if scaler is not None:
            with autocast(device_type=device.type):
                out = model(x)
                loss = criterion(out, y)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # CPU/MPS: Standard training (no mixed precision)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()


        total_loss += loss.item() * x.size(0)
        preds = out.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)


    return total_loss / total, correct / total




@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0


    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        loss = criterion(out, y)


        total_loss += loss.item() * x.size(0)
        preds = out.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)


    return total_loss / total, correct / total




def main():
    cfg = RegionConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✅ CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("⚠️  CUDA not available - using CPU")
    
    print(f"Using device: {device}")

    scaler = GradScaler(device="cuda") if torch.cuda.is_available() else None

    # Use ImageNet preprocessing (same as preprocessing module)
    tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


    dataset = datasets.ImageFolder("backend/app/datasets/region", transform=tfm)
    n = len(dataset)
    print(f"Total dataset size: {n}")
    
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    n_test = n - n_train - n_val


    train_set, val_set, test_set = random_split(dataset, [n_train, n_val, n_test])


    class_counts = np.bincount([train_set[i][1] for i in range(len(train_set))], minlength=cfg.num_classes)
    print(f"Class counts: {class_counts}")
    
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * cfg.num_classes
    class_weights_tensor = torch.FloatTensor(class_weights).to(device)
    print(f"Class weights: {class_weights}")


    # Optimized DataLoader (disable pin_memory on MPS)
    train_loader = DataLoader(
        train_set, 
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0 if device.type == "cpu" else 4,
        pin_memory=True
    )
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, num_workers=0 if device.type == "cpu" else 2)
    test_loader = DataLoader(test_set, batch_size=cfg.batch_size, num_workers=0 if device.type == "cpu" else 2)


    model = RegionClassifier(num_classes=cfg.num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


    best_val_acc = 0.0
    Path(cfg.model_path).parent.mkdir(parents=True, exist_ok=True)


    print(f"\n⚡ OPTIMIZED CUDA Region training for {cfg.epochs} epochs...")
    print(f"Batch size: {cfg.batch_size} (2x faster than 16)")
    print(f"Image size: {cfg.image_size} (3x faster than 224)")
    print("-" * 60)


    for epoch in range(cfg.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)


        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), cfg.model_path)
            print(f"✓ Saved best model with val_acc={val_acc:.4f}")


        print(f"Epoch {epoch+1}/{cfg.epochs} | train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")


    print("-" * 60)
    print(f"\nBest validation accuracy: {best_val_acc:.4f}")


    model.load_state_dict(torch.load(cfg.model_path, map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"\nModel saved to: {cfg.model_path}")



if __name__ == "__main__":
    main()