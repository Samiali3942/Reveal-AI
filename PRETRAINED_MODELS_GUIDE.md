# Pretrained Models Guide

## 📍 Where to Place Pretrained Models

**Directory:** `models/pretrained/`

Place all your pretrained model files in this directory.

## 📦 Required Model Files

The system expects the following pretrained model files:

### 1. CNN Feature Extractor
- **File:** `models/pretrained/cnn_extractor.pth`
- **Description:** DenseNet-121 feature extractor weights
- **Fallback:** If not found, uses ImageNet-pretrained DenseNet-121
- **Structure:**
  ```python
  {
      'features.*': DenseNet feature layers,
      'global_pool.*': Global average pooling,
      'feature_proj.*': Feature projection layer
  }
  ```

### 2. Classifier
- **File:** `models/pretrained/classifier.pth`
- **Description:** Binary classification layer (genuine vs manipulated)
- **Fallback:** If not found, uses randomly initialized weights
- **Structure:**
  ```python
  {
      'classifier.0.*': First fully connected layer,
      'classifier.1.*': ReLU activation,
      'classifier.2.*': Dropout,
      'classifier.3.*': Second fully connected layer,
      'classifier.4.*': ReLU activation,
      'classifier.5.*': Dropout,
      'classifier.6.*': Final classification layer
  }
  ```

### 3. Multi-Cue Fusion
- **File:** `models/pretrained/fusion.pth`
- **Description:** Attention-weighted fusion layer weights
- **Fallback:** If not found, uses randomly initialized weights
- **Structure:**
  ```python
  {
      'attention_nets.*': Attention networks for each feature type,
      'fusion_layer.*': Final fusion layers
  }
  ```

## 🔄 Automatic Loading

The system automatically loads these models during `DetectionEngine` initialization:

```python
from src.detection_engine.detection_engine import DetectionEngine

# Models are automatically loaded from models/pretrained/
engine = DetectionEngine()
```

**Console Output:**
- ✅ `"Loaded CNN extractor from models/pretrained/cnn_extractor.pth"`
- ⚠️ `"Warning: Could not load classifier: [error]"` (if file missing or corrupted)
- ℹ️ Uses fallback weights if models not found

## 🎯 How to Obtain Pretrained Models

### Option 1: Train Your Own Models

1. **Prepare Dataset:**
   - Place training images in `data/raw/`
   - Organize into genuine and manipulated folders

2. **Train Models:**
   ```python
   # Implement training script
   engine = DetectionEngine()
   # ... training code ...
   engine.save_models("models/pretrained")
   ```

3. **Models will be saved as:**
   - `models/pretrained/cnn_extractor.pth`
   - `models/pretrained/classifier.pth`
   - `models/pretrained/fusion.pth`

### Option 2: Download from Repository

If you have pretrained models available:
1. Download model files
2. Place them in `models/pretrained/`
3. Ensure filenames match exactly (case-sensitive)

### Option 3: Use Default Weights

If no pretrained models are provided:
- ✅ **CNN:** Uses ImageNet-pretrained DenseNet-121 (good starting point)
- ⚠️ **Classifier & Fusion:** Uses randomly initialized weights (needs training)

## 📝 Model Format

All models must be saved as PyTorch state dictionaries:

```python
import torch

# Save model
torch.save(model.state_dict(), "models/pretrained/model_name.pth")

# Load model (automatic in DetectionEngine)
state_dict = torch.load("models/pretrained/model_name.pth", map_location='cpu')
model.load_state_dict(state_dict)
```

## 🔍 Verifying Model Loading

Check console output when initializing DetectionEngine:

```python
from src.detection_engine.detection_engine import DetectionEngine

engine = DetectionEngine()
# Look for:
# - "Using device: cuda" or "Using device: cpu"
# - "Loaded CNN extractor from ..."
# - "Loaded classifier from ..."
# - "Loaded fusion from ..."
```

## ⚙️ Device Compatibility

Models are automatically loaded to the correct device:
- **CPU:** `map_location='cpu'`
- **GPU:** Automatically moved to CUDA if available

You can specify device:
```python
engine = DetectionEngine(device='cuda')  # or 'cpu'
```

## 🛠️ Troubleshooting

### Model Not Loading

**Issue:** Warning message about model not loading

**Solutions:**
1. Check file path: `models/pretrained/model_name.pth`
2. Verify file exists and is not corrupted
3. Check model architecture matches expected structure
4. Ensure PyTorch version compatibility

### Architecture Mismatch

**Issue:** `RuntimeError: Error(s) in loading state_dict`

**Solutions:**
1. Verify model was trained with same architecture
2. Check layer names match expected structure
3. Retrain models if architecture changed

### Missing Models

**Issue:** Models not found (this is OK!)

**Behavior:**
- System uses fallback weights
- CNN uses ImageNet pretrained (good)
- Classifier/Fusion use random weights (needs training)

## 📊 Model File Sizes (Approximate)

- `cnn_extractor.pth`: ~30-50 MB (DenseNet-121)
- `classifier.pth`: ~1-2 MB (small fully connected layers)
- `fusion.pth`: ~2-5 MB (attention and fusion layers)

**Total:** ~35-60 MB for all models

## 🔐 Best Practices

1. **Version Control:**
   - Add `models/pretrained/.gitkeep` (already included)
   - Use `.gitignore` for large model files
   - Store models in separate repository or cloud storage

2. **Backup:**
   - Keep backups of trained models
   - Document model training parameters

3. **Documentation:**
   - Note dataset used for training
   - Record training hyperparameters
   - Document model performance metrics

## 📚 Related Files

- `src/detection_engine/detection_engine.py` - Model loading logic
- `config/config.yaml` - Configuration (paths, model settings)
- `models/pretrained/README.md` - Additional model information

## ✅ Quick Checklist

- [ ] Create `models/pretrained/` directory (already done)
- [ ] Place `cnn_extractor.pth` (if available)
- [ ] Place `classifier.pth` (if available)
- [ ] Place `fusion.pth` (if available)
- [ ] Verify models load without errors
- [ ] Test detection with sample images

---

**Remember:** The system works without pretrained models (uses defaults), but performance will be better with properly trained models!
