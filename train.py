import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import numpy as np
from utils import get_price_mapping, get_data_transforms, load_datasets

# ---------- Configuration ----------
data_dir = 'data'
csv_path = 'prices.csv'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
batch_size = 32
num_epochs = 20
learning_rate = 0.001
num_workers = 4          # Number of parallel data loader processes
pin_memory = True        # Speeds up GPU transfer
model_names = ['alexnet', 'vgg16', 'googlenet', 'resnet50', 'efficientnet_b0']

# ---------- Model Factory ----------
def get_model(model_name, num_classes, pretrained=True):
    from torchvision import models
    if model_name == 'alexnet':
        model = models.alexnet(pretrained=pretrained)
        model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'vgg16':
        model = models.vgg16(pretrained=pretrained)
        model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'googlenet':
        # For pretrained=True, aux_logits must be True
        model = models.googlenet(pretrained=pretrained, aux_logits=True)
        model.fc = nn.Linear(1024, num_classes)
        # Replace auxiliary classifiers' final layers
        model.aux1.fc2 = nn.Linear(1024, num_classes)
        model.aux2.fc2 = nn.Linear(1024, num_classes)
    elif model_name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        model.fc = nn.Linear(2048, num_classes)
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier[1] = nn.Linear(1280, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model

# ---------- Main Training Function ----------
def main():
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load data
    price_map = get_price_mapping(csv_path)
    train_transforms, val_transforms = get_data_transforms()
    train_dataset, val_dataset, test_dataset, class_names = load_datasets(
        data_dir, train_transforms, val_transforms
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    num_classes = len(class_names)

    os.makedirs('models', exist_ok=True)
    results = {}

    for model_name in model_names:
        print(f"\n--- Training {model_name} ---")
        model = get_model(model_name, num_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=learning_rate,
                              momentum=0.9, weight_decay=0.0005)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

        best_val_acc = 0.0
        train_losses, val_losses, train_accs, val_accs = [], [], [], []
        start_time = time.time()

        for epoch in range(num_epochs):
            # Training phase
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                outputs = model(inputs)
                if isinstance(outputs, tuple):          # GoogLeNet with aux outputs
                    main_out, aux1, aux2 = outputs
                    loss = criterion(main_out, labels) + 0.3 * (criterion(aux1, labels) + criterion(aux2, labels))
                    _, preds = torch.max(main_out, 1)
                else:
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                loss.backward()
                optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

            epoch_train_loss = running_loss / total
            epoch_train_acc = correct / total
            train_losses.append(epoch_train_loss)
            train_accs.append(epoch_train_acc)

            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    if isinstance(outputs, tuple):
                        main_out, _, _ = outputs
                        loss = criterion(main_out, labels)
                        _, preds = torch.max(main_out, 1)
                    else:
                        loss = criterion(outputs, labels)
                        _, preds = torch.max(outputs, 1)

                    val_loss += loss.item() * inputs.size(0)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.size(0)

            epoch_val_loss = val_loss / val_total
            epoch_val_acc = val_correct / val_total
            val_losses.append(epoch_val_loss)
            val_accs.append(epoch_val_acc)

            print(f"Epoch {epoch+1}/{num_epochs} - Train Acc: {epoch_train_acc:.4f} Val Acc: {epoch_val_acc:.4f}")

            scheduler.step()

            # Save best model
            if epoch_val_acc > best_val_acc:
                best_val_acc = epoch_val_acc
                torch.save(model.state_dict(), f'models/{model_name}_best.pth')

        elapsed = time.time() - start_time
        results[model_name] = {
            'best_val_acc': best_val_acc,
            'train_time': elapsed,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_accs': train_accs,
            'val_accs': val_accs
        }
        print(f"{model_name} finished. Best val acc: {best_val_acc:.4f} Time: {elapsed:.2f}s")

    # Save training results
    torch.save(results, 'models/training_results.pth')
    print("\nAll models trained.")

# ---------- Entry Point ----------
if __name__ == '__main__':
    # This guard is essential on Windows to avoid multiprocessing bootstrapping errors
    main()