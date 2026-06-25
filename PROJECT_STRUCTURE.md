# Project Structure

Complete overview of the Image Forgery Detection System project structure.

## 📁 Directory Tree

```
Project/
│
├── 📄 main.py                          # Main entry point
├── 📄 example_usage.py                  # Example usage scripts
├── 📄 requirements.txt                 # Python dependencies
│
├── 📖 README.md                        # Full documentation
├── 📖 QUICKSTART.md                    # Quick start guide
├── 📖 PRETRAINED_MODELS_GUIDE.md      # Pretrained models guide
├── 📖 PROJECT_STRUCTURE.md            # This file
│
├── 📁 config/
│   └── config.yaml                     # System configuration
│
├── 📁 src/                             # Source code
│   ├── __init__.py
│   │
│   ├── 📁 preprocessing/               # Data preprocessing
│   │   ├── __init__.py
│   │   └── data_preprocessor.py       # Image preprocessing, augmentation, metadata
│   │
│   ├── 📁 features/                    # Feature extraction
│   │   ├── __init__.py
│   │   ├── handcrafted_features.py    # Frequency, texture, spatial, metadata
│   │   ├── cnn_features.py            # DenseNet-121 CNN features
│   │   └── jpeg_ghost.py              # JPEG ghost detection
│   │
│   ├── 📁 detection_engine/            # Main detection logic
│   │   ├── __init__.py
│   │   ├── detection_engine.py        # Main orchestrator
│   │   ├── multi_cue_fusion.py        # Feature fusion layer
│   │   ├── classifier.py              # Binary classifier
│   │   └── evaluator.py               # Performance evaluation
│   │
│   ├── 📁 explainable_output/          # Explanation generation
│   │   ├── __init__.py
│   │   └── explainable_generator.py   # Heatmaps & textual explanations
│   │
│   └── 📁 continual_learning/         # Feedback & learning
│       ├── __init__.py
│       └── feedback_system.py         # User feedback & continual learning
│
├── 📁 utils/                           # Utility functions
│   ├── __init__.py
│   ├── config_loader.py                # Configuration loading
│   └── image_utils.py                 # Image utilities
│
├── 📁 models/                          # Model files
│   └── 📁 pretrained/                  # ⭐ PRETRAINED MODELS GO HERE
│       ├── .gitkeep
│       ├── README.md
│       ├── cnn_extractor.pth          # ← Place CNN model here
│       ├── classifier.pth             # ← Place classifier here
│       └── fusion.pth                 # ← Place fusion model here
│
└── 📁 data/                            # Data directories
    ├── 📁 raw/                         # Raw input images
    ├── 📁 processed/                   # Preprocessed images
    └── 📁 feedback/                    # User feedback storage
```

## 🎯 Key Locations

### ⭐ Pretrained Models
**Location:** `models/pretrained/`

Place your pretrained model files here:
- `cnn_extractor.pth` - CNN feature extractor
- `classifier.pth` - Classification layer
- `fusion.pth` - Multi-cue fusion layer

**See:** `PRETRAINED_MODELS_GUIDE.md` for details

### 📝 Configuration
**Location:** `config/config.yaml`

Edit this file to customize:
- Preprocessing settings
- Model parameters
- Feature extraction options
- JPEG ghost detection settings
- Classification thresholds

### 📊 Data Directories
- `data/raw/` - Place input images here
- `data/processed/` - Preprocessed images (auto-generated)
- `data/feedback/` - User feedback storage (auto-generated)

### 📤 Output
**Location:** `output/` (created automatically)

Generated files:
- `heatmap.png` - Detection heatmap
- `overlaid.png` - Image with overlaid heatmap

## 🔄 Data Flow

```
Input Image (data/raw/)
    ↓
Preprocessing (src/preprocessing/)
    ↓
Feature Extraction (src/features/)
    ├── Handcrafted Features
    ├── CNN Features
    └── JPEG Ghost Detection
    ↓
Multi-Cue Fusion (src/detection_engine/)
    ↓
Classification (src/detection_engine/)
    ↓
Explainable Output (src/explainable_output/)
    ├── Heatmap
    ├── Textual Explanation
    └── Overlaid Visualization
    ↓
Output (output/)
```

## 🧩 Module Dependencies

```
main.py
    └── DetectionEngine
            ├── DataPreprocessor
            ├── HandcraftedFeatureExtractor
            ├── DenseNetFeatureExtractor
            ├── JPEGGhostDetector
            ├── MultiCueFusion
            ├── ForgeryClassifier
            └── ExplainableOutputGenerator
```

## 📦 Import Structure

```python
# Main entry
from src.detection_engine.detection_engine import DetectionEngine

# Individual components
from src.preprocessing.data_preprocessor import DataPreprocessor
from src.features.handcrafted_features import HandcraftedFeatureExtractor
from src.features.cnn_features import DenseNetFeatureExtractor
from src.features.jpeg_ghost import JPEGGhostDetector
from src.detection_engine.multi_cue_fusion import MultiCueFusion
from src.detection_engine.classifier import ForgeryClassifier
from src.explainable_output.explainable_generator import ExplainableOutputGenerator
from src.continual_learning.feedback_system import FeedbackCollector
```

## 🚀 Getting Started

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Place pretrained models** in `models/pretrained/` (optional)

3. **Run detection:**
   ```bash
   python main.py --image path/to/image.jpg
   ```

4. **Check output** in `output/` directory

## 📚 Documentation Files

- **README.md** - Complete system documentation
- **QUICKSTART.md** - Quick start guide
- **PRETRAINED_MODELS_GUIDE.md** - Detailed model guide
- **PROJECT_STRUCTURE.md** - This file

## 🔧 Configuration Files

- **config/config.yaml** - Main configuration
- **requirements.txt** - Python dependencies

## 📝 Notes

- All paths are relative to project root
- Models are loaded automatically if present
- Output directories are created automatically
- System works without pretrained models (uses defaults)

## 🎓 Learning Resources

- Check `example_usage.py` for code examples
- See `QUICKSTART.md` for basic usage
- Read `README.md` for detailed documentation

---

**Remember:** The most important location for pretrained models is `models/pretrained/`!
