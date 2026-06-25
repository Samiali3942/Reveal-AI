# Image Forgery Detection System

An advanced real-time, explainable image forgery detection system with continual learning capabilities.

## System Architecture

The system implements a comprehensive detection pipeline with the following components:

### 1. Detection Engine
- **Learned Features**: DenseNet-121 CNN for deep feature extraction
- **Handcrafted Features**: 
  - Frequency domain analysis (JPEG compression artifacts)
  - Texture-noise analysis (sensor-level residuals)
  - Spatial consistency analysis (geometric coherence)
  - Metadata analysis (EXIF inconsistencies)
- **Multi-Cue Fusion**: Attention-weighted fusion of all features
- **JPEG Ghost Detection**: Specialized module for detecting JPEG recompression artifacts

### 2. Explainable Output Generator
- **Visual Heatmaps**: Highlight suspicious regions
- **Textual Explanations**: Human-readable descriptions of detected anomalies
- **Overlaid Visualizations**: Combined heatmap and original image

### 3. User Feedback & Continual Learning
- **Feedback Collection**: Store user corrections and validations
- **Incremental Learning**: Update models based on user feedback
- **Adaptive Improvement**: System improves over time with new data

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create necessary directories:
```bash
mkdir -p models/pretrained data/raw data/processed data/feedback output
```

## Project Structure

```
Project/
├── main.py                          # Main entry point
├── config/
│   └── config.yaml                 # Configuration file
├── src/
│   ├── preprocessing/              # Data preprocessing
│   │   └── data_preprocessor.py
│   ├── features/                   # Feature extraction
│   │   ├── handcrafted_features.py
│   │   ├── cnn_features.py
│   │   └── jpeg_ghost.py
│   ├── detection_engine/           # Detection components
│   │   ├── detection_engine.py
│   │   ├── multi_cue_fusion.py
│   │   ├── classifier.py
│   │   └── evaluator.py
│   ├── explainable_output/         # Explanation generation
│   │   └── explainable_generator.py
│   └── continual_learning/         # Feedback and learning
│       └── feedback_system.py
├── utils/                          # Utility functions
│   ├── config_loader.py
│   └── image_utils.py
├── models/
│   └── pretrained/                 # Pretrained model files (place here)
├── data/                           # Data directories
│   ├── raw/
│   ├── processed/
│   └── feedback/
└── requirements.txt
```

## Pretrained Models

**Place your pretrained model files in `models/pretrained/`:**

- `cnn_extractor.pth` - DenseNet-121 feature extractor weights
- `classifier.pth` - Classification layer weights
- `fusion.pth` - Multi-cue fusion layer weights

The system will automatically load these if they exist. If not, it will use ImageNet-pretrained DenseNet-121 weights.

## Usage

### Basic Detection

```bash
python main.py --image path/to/image.jpg --mode detect
```

### With Custom Configuration

```bash
python main.py --image path/to/image.jpg --config config/custom_config.yaml
```

### Using GPU

```bash
python main.py --image path/to/image.jpg --device cuda
```

## Configuration

Edit `config/config.yaml` to customize:

- **Preprocessing**: Image size, normalization, augmentation
- **Model**: CNN backbone, dropout, feature dimensions
- **Features**: Enable/disable specific feature extractors
- **JPEG Ghost**: Quality range, filtering parameters
- **Fusion**: Attention mechanism settings
- **Classification**: Threshold, optimization metric
- **Explainable**: Heatmap method, highlight threshold
- **Continual Learning**: Feedback buffer, retrain interval

## Features

### Data Preprocessing
- Automatic resizing to 128×128
- Normalization to [0, 1]
- Data augmentation (flip, rotation, contrast, noise)
- EXIF metadata extraction

### Handcrafted Features
- **Frequency Analysis**: DCT-based compression artifact detection
- **Texture-Noise**: High-pass filter residual analysis
- **Spatial Consistency**: Edge and gradient coherence checking
- **Metadata**: EXIF information validation

### CNN Features
- DenseNet-121 backbone (ImageNet pretrained)
- Hierarchical feature extraction
- Activation maps for explainability

### JPEG Ghost Detection
- Multi-quality recompression (Q=40 to Q=100)
- SSIM and SSD computation
- Ghost artifact localization
- Gaussian filtering for noise reduction

### Multi-Cue Fusion
- Attention-weighted feature combination
- Learnable reliability scores
- Adaptive feature importance

### Classification
- Binary classification (genuine vs manipulated)
- Probability outputs
- Configurable threshold

### Explainable Output
- Combined heatmaps from all features
- Region highlighting
- Textual explanations with specific anomaly descriptions
- Overlaid visualizations

## Evaluation

The system supports evaluation on standard datasets:
- CASIA 2.0
- FaceForensics++
- Real vs Fake Images Dataset

Metrics: Accuracy, Precision, Recall, F1-Score, AUC-ROC

## Continual Learning

1. User provides feedback on detection results
2. Feedback is stored in `data/feedback/`
3. When buffer reaches threshold, model is incrementally updated
4. System adapts to new patterns and improves over time

## Development

### Adding New Features

1. Create feature extractor in `src/features/`
2. Add to `HandcraftedFeatureExtractor` or create new extractor
3. Update `MultiCueFusion` to include new features
4. Update configuration file

### Training Custom Models

1. Prepare dataset in `data/raw/`
2. Implement training script (see TODO in `main.py`)
3. Train and save models to `models/pretrained/`

## Notes

- The system is designed for real-time processing
- All images are preprocessed to 128×128 for consistency
- GPU acceleration recommended for CNN inference
- JPEG Ghost detection is computationally intensive but highly effective

## Citation

If you use this system, please cite the relevant papers on:
- JPEG Ghost detection (Farid 2009, Singh 2022)
- Multi-cue fusion for image forensics
- Explainable AI for forensics

## License

[Specify your license here]

## Contact

[Your contact information]
