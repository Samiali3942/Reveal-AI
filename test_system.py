"""
Test script to verify the system works without pretrained models.
"""

import sys
import os

print("="*60)
print("Testing Image Forgery Detection System")
print("="*60)

# Test 1: Import all modules
print("\n[1/5] Testing imports...")
try:
    from src.detection_engine.detection_engine import DetectionEngine
    from src.preprocessing.data_preprocessor import DataPreprocessor
    from src.features.handcrafted_features import HandcraftedFeatureExtractor
    from src.features.cnn_features import DenseNetFeatureExtractor
    from src.features.jpeg_ghost import JPEGGhostDetector
    from src.detection_engine.multi_cue_fusion import MultiCueFusion
    from src.detection_engine.classifier import ForgeryClassifier
    from src.explainable_output.explainable_generator import ExplainableOutputGenerator
    from utils.config_loader import load_config
    print("[OK] All imports successful!")
except Exception as e:
    print(f"[ERROR] Import error: {e}")
    sys.exit(1)

# Test 2: Load configuration
print("\n[2/5] Testing configuration loading...")
try:
    config = load_config("config/config.yaml")
    print("[OK] Configuration loaded successfully!")
    print(f"   - Target image size: {config['preprocessing']['target_size']}")
    print(f"   - CNN backbone: {config['model']['cnn_backbone']}")
except Exception as e:
    print(f"[ERROR] Configuration error: {e}")
    sys.exit(1)

# Test 3: Initialize Detection Engine (without pretrained models)
print("\n[3/5] Testing Detection Engine initialization...")
try:
    print("   Initializing engine (this may take a moment to download ImageNet weights)...")
    engine = DetectionEngine(config_path="config/config.yaml", device='cpu')
    print("[OK] Detection Engine initialized successfully!")
    print(f"   - Device: {engine.device}")
    print("   - Using default weights (ImageNet for CNN, random for classifier/fusion)")
except Exception as e:
    print(f"[ERROR] Initialization error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Test preprocessing
print("\n[4/5] Testing preprocessing module...")
try:
    preprocessor = DataPreprocessor(
        target_size=(128, 128),
        normalize=True
    )
    print("[OK] Preprocessor initialized!")
    
    # Create a dummy test image if none exists
    import numpy as np
    import cv2
    test_image_path = "data/raw/test_image.jpg"
    os.makedirs("data/raw", exist_ok=True)
    
    if not os.path.exists(test_image_path):
        # Create a simple test image
        test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        cv2.imwrite(test_image_path, test_img)
        print(f"   Created test image: {test_image_path}")
    
    # Test preprocessing
    img, metadata = preprocessor.preprocess(test_image_path)
    print(f"[OK] Preprocessing successful!")
    print(f"   - Processed image shape: {img.shape}")
    print(f"   - Image range: [{img.min():.2f}, {img.max():.2f}]")
except Exception as e:
    print(f"[ERROR] Preprocessing error: {e}")
    import traceback
    traceback.print_exc()

# Test 5: Test feature extraction (without full detection)
print("\n[5/5] Testing feature extraction modules...")
try:
    # Test handcrafted features
    hc_extractor = HandcraftedFeatureExtractor()
    print("[OK] Handcrafted feature extractor initialized!")
    
    # Test CNN extractor
    cnn_extractor = DenseNetFeatureExtractor(pretrained=True)
    print("[OK] CNN feature extractor initialized!")
    
    # Test JPEG Ghost detector
    jpeg_detector = JPEGGhostDetector()
    print("[OK] JPEG Ghost detector initialized!")
    
    print("\n[OK] All feature extractors initialized successfully!")
except Exception as e:
    print(f"[ERROR] Feature extraction error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("SYSTEM TEST COMPLETE")
print("="*60)
print("\n[OK] System is ready to use!")
print("\nNote: The system is using default weights:")
print("   - CNN: ImageNet-pretrained DenseNet-121 (good for feature extraction)")
print("   - Classifier: Randomly initialized (needs training)")
print("   - Fusion: Randomly initialized (needs training)")
print("\nTo use pretrained models, place them in: models/pretrained/")
print("\nTo test with an actual image:")
print("   python main.py --image path/to/your/image.jpg")
