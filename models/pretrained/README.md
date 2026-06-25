# Pretrained Models Directory

Place your pretrained model files in this directory.

## Required Model Files

The system will automatically load these pretrained models if they exist:

1. **`cnn_extractor.pth`**
   - DenseNet-121 feature extractor weights
   - If not found, system uses ImageNet-pretrained weights
   - Expected state dict keys:
     - `features.*` (DenseNet feature layers)
     - `global_pool.*`
     - `feature_proj.*`

2. **`classifier.pth`**
   - Binary classification layer weights
   - If not found, uses randomly initialized weights
   - Expected state dict keys:
     - `classifier.*` (fully connected layers)

3. **`fusion.pth`**
   - Multi-cue fusion layer weights
   - If not found, uses randomly initialized weights
   - Expected state dict keys:
     - `attention_nets.*` (attention networks for each feature)
     - `fusion_layer.*` (final fusion layers)

## Model Training

To train your own models:

1. Prepare your dataset in `data/raw/`
2. Implement training script (see TODO in `main.py`)
3. Train models using the detection engine components
4. Save models using:
   ```python
   engine = DetectionEngine()
   engine.save_models("models/pretrained")
   ```

## Model Format

All models should be saved as PyTorch state dictionaries (`.pth` files):

```python
torch.save(model.state_dict(), "models/pretrained/model_name.pth")
```

## Loading Models

Models are automatically loaded during `DetectionEngine` initialization. Check console output for loading status.

## Notes

- Models are loaded to the device specified in configuration (CPU/GPU)
- If a model file is missing, the system will use default weights (ImageNet for CNN, random for others)
- Ensure model architectures match the expected structure
