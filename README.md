# CNN-Based Product Recognition and Price Estimation System

## Overview

A comprehensive deep learning system for automated product recognition and price estimation using Convolutional Neural Networks (CNNs). This project combines multiple state-of-the-art deep learning architectures with YOLO object detection to identify products from images and estimate their prices in real-time.

The system features a web-based interface built with Streamlit, allowing users to upload product images and get instant predictions with high accuracy.

## Key Features

✨ **Multiple CNN Architectures**
- AlexNet
- VGG16
- GoogleNet (Inception)
- ResNet50
- EfficientNet B0

🎯 **Object Detection**
- YOLO v8 integration for precise product localization
- Support for multi-product detection in single images

💰 **Price Estimation**
- Automatic price mapping based on product classification
- Real-time predictions with confidence scores

🖥️ **Web Interface**
- Interactive Streamlit dashboard
- Image upload and visualization
- Comparison view of model predictions

📊 **Evaluation & Analysis**
- Comprehensive model performance metrics
- Confusion matrices and classification reports
- Training history visualization

## Project Structure

```
CNN-Based-Product-Recognition-and-Price-Estimation-System/
├── app.py                      # Streamlit web application
├── train.py                    # Model training script
├── evaluate.py                 # Model evaluation script
├── models.py                   # Model architecture definitions
├── utils.py                    # Utility functions
├── prices.csv                  # Product-price mapping
├── models/                     # Trained model weights
│   ├── alexnet_best.pth
│   ├── vgg16_best.pth
│   ├── googlenet_best.pth
│   ├── resnet50_best.pth
│   ├── efficientnet_b0_best.pth
│   ├── training_results.pth
│   └── comparison.csv
├── data/                       # Image dataset (organized by product category)
└── requirements.txt            # Project dependencies
```

## Requirements

- Python 3.8+
- PyTorch
- TorchVision
- Streamlit
- YOLO v8 (ultralytics)
- OpenCV
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ros1nant/CNN-Based-Product-Recognition-and-Price-Estimation-System.git
cd CNN-Based-Product-Recognition-and-Price-Estimation-System
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare Dataset

- Organize your product images in the `data/` directory
- Structure: `data/[product_category]/[image.jpg]`
- Ensure `prices.csv` contains the product categories and their prices

### 5. Configure Prices

Update `prices.csv` with your product categories and prices:

```csv
category,price
apple,1.5
banana,0.75
orange,2.0
```

## Usage

### Training Models

To train all models on your dataset:

```bash
python train.py
```

**Training Configuration:**
- Batch size: 32
- Epochs: 20
- Learning rate: 0.001
- Train/Val/Test split: 70%/15%/15%
- Data augmentation enabled (random crop, flip, rotation, color jitter)

### Evaluating Models

To evaluate trained models and generate performance reports:

```bash
python evaluate.py
```

This will:
- Load all trained models
- Evaluate on test set
- Generate confusion matrices
- Create comparison reports
- Save results to `models/comparison.csv`

### Running Web Interface

To launch the interactive Streamlit application:

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

**Features:**
- Upload product images
- View detection and classification results
- Compare predictions across multiple models
- Get estimated prices instantly
- Visualize model confidence scores

## Models Description

### AlexNet
- Classic deep CNN architecture
- Fast inference
- Good for small to medium-sized images

### VGG16
- Deeper architecture with small 3×3 filters
- Excellent feature extraction
- Requires more computational resources

### GoogleNet (Inception)
- Multi-scale feature extraction
- Efficient architecture with inception modules
- Good balance between accuracy and speed

### ResNet50
- Residual connections for training stability
- Deep architecture (50 layers)
- State-of-the-art performance on image classification

### EfficientNet B0
- Mobile-optimized architecture
- Compound scaling approach
- Excellent efficiency-accuracy trade-off

## Data Format

### prices.csv

```
category,price
product_name_1,price_1
product_name_2,price_2
...
```

### Dataset Organization

```
data/
├── product_category_1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── product_category_2/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── ...
```

## Performance Metrics

After evaluation, the system generates:

- **Accuracy**: Overall classification accuracy
- **Precision**: True positive rate among positive predictions
- **Recall**: True positive rate among actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification breakdown
- **ROC-AUC**: Area under receiver operating characteristic curve

## Results

Results are saved in:
- `models/comparison.csv` - Model comparison metrics
- `models/training_results.pth` - Training history for each model

## Configuration Options

### In `train.py`:

```python
batch_size = 32          # Adjust based on GPU memory
num_epochs = 20          # Training epochs
learning_rate = 0.001    # Optimizer learning rate
num_workers = 4          # Data loader workers
device = 'cuda'          # 'cuda' for GPU, 'cpu' for CPU
```

### In `app.py`:

```python
best_model_name = 'alexnet'  # Change to your best model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

## Device Configuration

The system automatically detects and uses:
- **CUDA GPU** if available (recommended for faster training)
- **CPU** as fallback

Check your setup:

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Troubleshooting

### Out of Memory (OOM) Error
- Reduce `batch_size` in training scripts
- Use a smaller model (EfficientNet B0)
- Enable GPU memory optimization

### Slow Training
- Increase `num_workers` in DataLoader
- Ensure `pin_memory=True` is set
- Use GPU acceleration

### Model Not Found
- Ensure trained model files exist in `models/` directory
- Check model file names match configuration
- Re-train if necessary

### YOLO Detection Issues
- Verify YOLO model is downloaded correctly
- Check image resolution and quality
- Adjust confidence thresholds in `app.py`

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature suggestions.

## License

This project is open source and available under the MIT License.

## Acknowledgments

- PyTorch team for the excellent deep learning framework
- Ultralytics for YOLO v8 implementation
- Streamlit for the web framework
- Original paper authors: AlexNet, VGG, GoogleNet, ResNet, EfficientNet

## Contact

For questions or support, please open an issue on GitHub.

---

**Last Updated:** 2026-06-08
**Version:** 1.0.0
