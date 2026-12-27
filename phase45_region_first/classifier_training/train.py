"""
PyTorch ResNet-18 Classifier Training Script with Class-Weighted Cross-Entropy
"""
import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import numpy as np

sys.path.insert(0, "e:/Trocr")

CLASS_MAPPING = {"HANDWRITTEN": 0, "MIXED": 1, "OTHER": 2, "PRINTED": 3}
REV_MAPPING = {v: k for k, v in CLASS_MAPPING.items()}

class CropDataset(Dataset):
    def __init__(self, csv_path: str, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_p = row['image_path']
        label_str = row['class']
        label = CLASS_MAPPING[label_str]

        try:
            img = Image.open(img_p).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (0, 0, 0))

        if self.transform:
            img = self.transform(img)

        return img, label

def train_resnet():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for training: {device}")

    # Data Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_ds = CropDataset('phase45_region_first/classifier_training/classifier_train.csv', train_transform)
    val_ds = CropDataset('phase45_region_first/classifier_training/classifier_validation.csv', val_transform)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    # Class weights to handle MIXED (126 samples) imbalance
    counts = [0] * 4
    for _, l in train_ds:
        counts[l] += 1
    
    total = sum(counts)
    weights = [total / (4.0 * max(c, 1)) for c in counts]
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)
    print(f"Calculated Class Weights: {weights}")

    # Load ResNet-18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 4)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_macro_f1 = 0.0
    out_dir = 'phase45_region_first/classifier_training'
    history = []

    epochs = 5  # Quick effective fine-tuning on crops
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        epoch_loss = running_loss / len(train_ds)

        # Validation phase
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                outputs = model(imgs)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        from sklearn.metrics import classification_report, f1_score
        val_acc = np.mean(all_preds == all_labels)
        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        report = classification_report(all_labels, all_preds, target_names=["HANDWRITTEN", "MIXED", "OTHER", "PRINTED"], output_dict=True, zero_division=0)

        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {epoch_loss:.4f} - Val Acc: {val_acc:.4f} - Macro F1: {macro_f1:.4f}")

        history.append({
            'epoch': epoch + 1,
            'train_loss': epoch_loss,
            'val_acc': val_acc,
            'macro_f1': macro_f1
        })

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            torch.save(model.state_dict(), os.path.join(out_dir, 'best_model.pt'))
            print(f" Saved new best checkpoint with Macro F1: {macro_f1:.4f}")

    # Save metadata
    with open(os.path.join(out_dir, 'class_mapping.json'), 'w') as f:
        json.dump(CLASS_MAPPING, f, indent=2)
    pd.DataFrame(history).to_csv(os.path.join(out_dir, 'training_history.csv'), index=False)
    print("Training finished.")

if __name__ == "__main__":
    train_resnet()
