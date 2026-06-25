# Quick Start Guide

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify installation:**
   ```bash
   python -c "import torch; print(f'PyTorch: {torch.__version__}')"
   python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
   ```

## Pretrained Models

### Where to Place Pretrained Models

Place your pretrained model files in: **`models/pretrained/`**

Required files:
- `cnn_extractor.pth` - CNN feature extractor
- `classifier.pth` - Classification layer
- `fusion.pth` - Multi-cue fusion layer

**Note:** If these files are not present, the system will:
- Use ImageNet-pretrained DenseNet-121 for CNN features
- Use randomly initialized weights for classifier and fusion layers

### Getting Pretrained Models

1. **Train your own models** using the provided architecture
2. **Download pretrained models** from your model repository
3. **Use transfer learning** from ImageNet-pretrained DenseNet-121

## Basic Usage

### Detect Forgery in an Image

```bash
python main.py --image path/to/your/image.jpg
```

### Output

The system will:
1. Process the image through the detection pipeline
2. Display detection results (genuine/manipulated)
3. Generate explainable output:
   - Heatmap visualization
   - Textual explanation
   - Overlaid image
4. Save outputs to `output/` directory

### Example Output

```
============================================================
DETECTION RESULT
============================================================
Prediction: MANIPULATED
Confidence: 87.45%

Probabilities:
  Genuine:    12.55%
  Manipulated: 87.45%

Explanation:
Image detected as MANIPULATED with 87.45% confidence. JPEG ghost 
artifacts detected in 2 region(s). Detected anomalies: compression 
inconsistency, texture anomaly.

Output saved to:
  Heatmap: output/heatmap.png
  Overlaid: output/overlaid.png
============================================================
```

## Configuration

Edit `config/config.yaml` to customize:

- **Image preprocessing** (size, normalization, augmentation)
- **Feature extraction** (enable/disable specific features)
- **JPEG Ghost detection** (quality range, filtering)
- **Classification threshold**
- **Explainable output** settings

## Advanced Usage

### Use GPU

```bash
python main.py --image image.jpg --device cuda
```

### Custom Configuration

```bash
python main.py --image image.jpg --config config/custom_config.yaml
```

### Evaluation Mode

```bash
python main.py --mode evaluate
```

## Project Structure Overview

```
Project/
├── main.py                    # Entry point
├── config/                    # Configuration files
├── src/                       # Source code
│   ├── preprocessing/        # Image preprocessing
│   ├── features/            # Feature extraction
│   ├── detection_engine/    # Main detection logic
│   ├── explainable_output/  # Explanation generation
│   └── continual_learning/  # Feedback system
├── models/
│   └── pretrained/          # ⭐ Place pretrained models here
├── data/                    # Data directories
└── output/                  # Generated outputs
```

## Troubleshooting

### Import Errors

If you get import errors, ensure you're running from the project root:
```bash
cd "E:\Study Material\BE Project\Project"
python main.py --image test.jpg
```

### CUDA/GPU Issues

If GPU is not available, the system automatically falls back to CPU:
```bash
# Force CPU usage
python main.py --image test.jpg --device cpu
```

### Model Loading Warnings

If you see warnings about missing model files, this is normal if you haven't placed pretrained models yet. The system will use default weights.

## Next Steps

1. **Place pretrained models** in `models/pretrained/` (if available)
2. **Test with sample images**
3. **Customize configuration** in `config/config.yaml`
4. **Implement training pipeline** for your dataset
5. **Set up continual learning** with user feedback

## Support

For issues or questions, refer to:
- `README.md` - Full documentation
- `config/config.yaml` - Configuration options
- `models/pretrained/README.md` - Model information
