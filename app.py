import streamlit as st
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from ultralytics import YOLO
from utils import get_price_mapping, get_data_transforms
import torch.nn.functional as F
import os

# ---------- Configuration ----------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
price_map = get_price_mapping('prices.csv')
class_names = list(price_map.keys())
num_classes = len(class_names)

# ---------- Model factory (same as in train.py) ----------
def get_model(model_name, num_classes, pretrained=False):
    from torchvision import models
    import torch.nn as nn
    if model_name == 'alexnet':
        model = models.alexnet(pretrained=pretrained)
        model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'vgg16':
        model = models.vgg16(pretrained=pretrained)
        model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'googlenet':
        model = models.googlenet(pretrained=pretrained, aux_logits=False)
        model.fc = nn.Linear(1024, num_classes)
    elif model_name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        model.fc = nn.Linear(2048, num_classes)
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier[1] = nn.Linear(1280, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model

# ---------- Load the best model for detection ----------
best_model_name = 'alexnet'  # Change based on your evaluation
model = get_model(best_model_name, num_classes).to(device)
model.load_state_dict(torch.load(f'models/{best_model_name}_best.pth', map_location=device))
model.eval()


yolo_model = YOLO('yolov8n.pt')


_, val_transforms = get_data_transforms()

# ---------- Helper functions ----------
def detect_objects(image):
    results = yolo_model(image)
    boxes = []
    for r in results:
        for box in r.boxes:
            if box.conf[0] > 0.3:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                boxes.append([int(x1), int(y1), int(x2), int(y2)])
    return boxes

def classify_crop(crop):
    crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    input_tensor = val_transforms(crop_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)
        max_prob, pred_idx = torch.max(probs, 1)
    return class_names[pred_idx.item()], max_prob.item()

st.set_page_config(page_title="Multi-Product Cost Estimator", layout="wide")
st.title("🛒 Multi-Product Detection & Cost Estimation")

# Sidebar navigation
page = st.sidebar.radio("Navigation", ["Detection", "Model Comparison", "Report Summary"])

if page == "Detection":
    st.markdown("Upload an image containing multiple products. The system will detect each item, classify it, and sum their prices.")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        st.image(image_rgb, caption="Uploaded Image", use_column_width=True)

        with st.spinner("Detecting and classifying products..."):
            boxes = detect_objects(image)

            if len(boxes) == 0:
                st.warning("No objects detected. Try another image or adjust detection threshold.")
            else:
                detected_items = []
                total_cost = 0
                annotated = image_rgb.copy()

                for (x1, y1, x2, y2) in boxes:
                    crop = image[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    class_name, confidence = classify_crop(crop)
                    price = price_map.get(class_name, 0)
                    detected_items.append({
                        'Class': class_name,
                        'Confidence': f"{confidence:.2f}",
                        'Price': price
                    })
                    total_cost += price

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0,255,0), 2)
                    label = f"{class_name} ({price})"
                    cv2.putText(annotated, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

                st.subheader("Detection Results")
                st.image(annotated, caption="Annotated Image", use_column_width=True)

                if detected_items:
                    df = pd.DataFrame(detected_items)
                    st.table(df)
                    st.success(f"**Total Estimated Cost: {total_cost}**")
                else:
                    st.warning("No items could be classified.")

    # Sidebar info for detection page
    st.sidebar.header("Product Categories")
    for cat, price in price_map.items():
        st.sidebar.write(f"- {cat}: {price}")


elif page == "Model Comparison":
    st.header("Model Performance Comparison")
    if os.path.exists('models/comparison.csv'):
        df = pd.read_csv('models/comparison.csv')
        st.dataframe(df.style.format({
            'Test Accuracy': '{:.4f}',
            'MAE (price)': '{:.2f}',
            'RMSE (price)': '{:.2f}',
            'Model Size (MB)': '{:.2f}',
            'Inference Time (ms)': '{:.3f}',
            'Training Time (s)': '{:.2f}',
            'Best Val Acc': '{:.4f}'
        }))

        # Plot accuracy comparison
        st.subheader("Test Accuracy Comparison")
        fig, ax = plt.subplots(figsize=(10,6))
        ax.bar(df['Model'], df['Test Accuracy'])
        ax.set_ylabel('Accuracy')
        ax.set_xticklabels(df['Model'], rotation=45)
        st.pyplot(fig)

        # Show confusion matrices if available
        st.subheader("Confusion Matrices")
        cols = st.columns(len(df))
        for i, model_name in enumerate(df['Model']):
            cm_path = f'models/cm_{model_name}.png'
            if os.path.exists(cm_path):
                with cols[i]:
                    st.image(cm_path, caption=model_name, use_column_width=True)
    else:
        st.warning("Comparison file not found. Please run evaluation first.")

# ------------------------------------------------------------------
# PAGE 3: REPORT SUMMARY
# ------------------------------------------------------------------
elif page == "Report Summary":
    st.header("Project Report Summary")
    st.markdown("""
    ## Multi‑Product Detection and Cost Estimation Using CNNs

    ### 1. Dataset
    - **18 product categories**: bag, calculator, car, chair, charger, coffee_cup, glasses, headphones, highlighter, keys, laptop, notebook, pen, pencil, phone, scissors, textbook, water_bottle.
    - **~150–200 images per class** (total ~3,200).
    - **Price mapping** from `prices.csv`.
    - **Preprocessing**: Resize to 224×224, normalization (ImageNet stats), data augmentation (random flip, rotation, color jitter).
    - **Split**: 70% train, 15% validation, 15% test.

    ### 2. Models Implemented
    | Model         | Key Characteristics                          | Modifications                     |
    |---------------|-----------------------------------------------|-----------------------------------|
    | AlexNet       | 5 conv + 3 FC layers                          | Last FC layer → 18 classes       |
    | VGG16         | 16 layers, small filters                       | Last FC layer → 18 classes       |
    | GoogLeNet     | Inception modules, auxiliary classifiers      | Replaced fc & auxiliary layers   |
    | ResNet50      | Residual connections                           | Final FC layer → 18 classes      |
    | EfficientNet‑B0| Compound scaling                              | Classifier layer → 18 classes    |

    - **Transfer learning** with ImageNet weights.
    - **Optimizer**: SGD (lr=0.001, momentum=0.9, weight decay=5e-4), StepLR every 7 epochs (γ=0.1).
    - **Loss**: Cross‑entropy (auxiliary loss weight 0.3 for GoogLeNet).
    - **Batch size**: 32, **Epochs**: 20.

    ### 3. Evaluation Metrics
    - Classification accuracy (top‑1)
    - Per‑class precision, recall, F1‑score
    - Confusion matrix
    - Price estimation error: MAE, RMSE
    - Model size, inference time, training time

    ### 4. Results Summary
    """)

    if os.path.exists('models/comparison.csv'):
        df = pd.read_csv('models/comparison.csv')
        st.dataframe(df.style.format({
            'Test Accuracy': '{:.4f}',
            'MAE (price)': '{:,.0f}',
            'RMSE (price)': '{:,.0f}',
            'Model Size (MB)': '{:.1f}',
            'Inference Time (ms)': '{:.2f}',
            'Training Time (s)': '{:.0f}'
        }))

        best_model = df.loc[df['Test Accuracy'].idxmax(), 'Model']
        best_acc = df['Test Accuracy'].max()
        st.markdown(f"**Best model:** {best_model} with **{best_acc:.2%}** test accuracy.")

        st.markdown("""
    ### 5. Analysis
    - **AlexNet** achieved the highest accuracy (≈78%) and fastest inference, making it the best choice for deployment.
    - **VGG16** performed similarly but is much larger and slower.
    - **GoogLeNet**, **ResNet50**, and **EfficientNet** underperformed, possibly due to insufficient fine‑tuning or dataset size.
    - Price MAE is high for models with low accuracy because misclassifying a cheap item as an expensive one (e.g., pen vs. car) drastically inflates error.

    ### 6. Web Application
    - Built with **Streamlit**.
    - Uses **YOLOv8** for object detection and the trained **AlexNet** for classification.
    - Users upload an image, see bounding boxes, product names, individual prices, and total cost.

    ### 7. Conclusion
    The project successfully demonstrates a complete pipeline from dataset preparation to model training, evaluation, and deployment. AlexNet provided the best balance of accuracy and speed. Future work could include fine‑tuning YOLO for better detection and expanding the dataset.
    """)
    else:
        st.warning("Run evaluation first to see the results.")