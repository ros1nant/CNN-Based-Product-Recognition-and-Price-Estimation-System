import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torch.utils.data import DataLoader

# Import model factory from train (which now has get_model at top level)
from train import get_model
from utils import get_price_mapping, get_data_transforms, load_datasets

def main():
    # ---------- Configuration ----------
    data_dir = 'data'
    csv_path = 'prices.csv'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 32
    num_workers = 4          # Must be >0 for speed, but requires guard
    model_names = ['alexnet', 'vgg16', 'googlenet', 'resnet50', 'efficientnet_b0']

    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ---------- Reload data and class names ----------
    price_map = get_price_mapping(csv_path)
    train_transforms, val_transforms = get_data_transforms()
    train_dataset, val_dataset, test_dataset, class_names = load_datasets(
        data_dir, train_transforms, val_transforms
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    num_classes = len(class_names)

    # Load training results (optional, for comparison)
    results = torch.load('models/training_results.pth')

    # ---------- Evaluate each model ----------
    report = []
    for model_name in model_names:
        print(f"\nEvaluating {model_name}...")
        model = get_model(model_name, num_classes).to(device)
        model.load_state_dict(torch.load(f'models/{model_name}_best.pth', map_location=device))
        model.eval()

        all_preds = []
        all_labels = []
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                # Handle GoogLeNet auxiliary outputs
                if isinstance(outputs, tuple):
                    outputs = outputs[0]  # take main output only
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Classification metrics
        acc = accuracy_score(all_labels, all_preds)
        cm = confusion_matrix(all_labels, all_preds)
        cr = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)

        # Price estimation
        pred_prices = [price_map[class_names[p]] for p in all_preds]
        true_prices = [price_map[class_names[l]] for l in all_labels]
        mae = np.mean(np.abs(np.array(pred_prices) - np.array(true_prices)))
        rmse = np.sqrt(np.mean((np.array(pred_prices) - np.array(true_prices))**2))

        # Model size (MB)
        param_size = sum(p.numel() for p in model.parameters()) * 4 / (1024**2)  # float32

        # Inference speed (batch of 1)
        dummy = torch.randn(1, 3, 224, 224).to(device)
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        repetitions = 100
        timings = []
        with torch.no_grad():
            for _ in range(10):  # warmup
                _ = model(dummy)
            for _ in range(repetitions):
                starter.record()
                _ = model(dummy)
                ender.record()
                torch.cuda.synchronize()
                timings.append(starter.elapsed_time(ender))
        inference_time = np.mean(timings)  # ms

        report.append({
            'Model': model_name,
            'Test Accuracy': acc,
            'MAE (price)': mae,
            'RMSE (price)': rmse,
            'Model Size (MB)': param_size,
            'Inference Time (ms)': inference_time,
            'Training Time (s)': results[model_name]['train_time'],
            'Best Val Acc': results[model_name]['best_val_acc']
        })

        # Plot confusion matrix
        plt.figure(figsize=(10,8))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.tight_layout()
        plt.savefig(f'models/cm_{model_name}.png')
        plt.close()

    # Save comparison table
    df_report = pd.DataFrame(report)
    df_report.to_csv('models/comparison.csv', index=False)
    print("\n" + df_report.to_string())

    # Plot accuracy comparison
    plt.figure(figsize=(10,6))
    plt.bar(df_report['Model'], df_report['Test Accuracy'])
    plt.title('Test Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('models/acc_comparison.png')
    plt.show()

if __name__ == '__main__':
    # This guard is essential on Windows to avoid multiprocessing bootstrapping errors
    main()