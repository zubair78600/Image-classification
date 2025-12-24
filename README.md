# Image Classification & Sorting Tool

A standalone desktop application to classify and sort images into "Apparel" and "Product" categories using a custom-trained MobileNetV2 model.

## Features
- **Auto-Sorting**: Move images into organized folders.
- **Accuracy**: Fine-tuned on specific dataset with >97% accuracy.
- **Standalone**: Runs as a native app on macOS and Windows (via build).
- **Batch Processing**: Optimized for speed.

## Quick Start (For Developers)

### Prerequisites
- Python 3.10+
- Pip

### Installation
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running Source Code
To run the sorter app directly:
```bash
python sort_app.py
```

To re-train the model:
```bash
python train_classifier.py
```
(Note: You need the `Apparel` and `Product` source folders in the root directory for training).

## Building the Standalone App

### macOS
Run the PyInstaller command:
```bash
pyinstaller --name "ImageClassifier" --onedir --windowed --clean --noconfirm sort_app.py
```
Then copy the `mobilenet_v2_classifier.keras` model into the `dist/model/` folder or root.

### Windows
Double-click `build_windows.bat`.

## Project Structure
- `sort_app.py`: Main application GUI and logic.
- `train_classifier.py`: Training script with Data Augmentation and Fine Tuning.
- `mobilenet_v2_classifier.keras`: The trained model.
