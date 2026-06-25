"""
Main Detection Engine orchestrator.
"""

import os
from typing import Dict

import numpy as np
import torch

from src.preprocessing.data_preprocessor import DataPreprocessor
from src.features.handcrafted_features import HandcraftedFeatureExtractor
from src.features.cnn_features import DenseNetFeatureExtractor
from src.features.jpeg_ghost import JPEGGhostDetector
from src.detection_engine.multi_cue_fusion import MultiCueFusion   # ✅ UPDATED IMPORT
from src.detection_engine.classifier import ForgeryClassifier
from src.explainable_output.explainable_generator import ExplainableOutputGenerator
from utils.config_loader import load_config


class DetectionEngine:
    """Main detection engine that orchestrates all components."""

    def __init__(self, config_path: str = "config/config.yaml",
                 device: str = None):

        # --------------------------------------------------
        # Load config
        # --------------------------------------------------
        self.config = load_config(config_path)

        # --------------------------------------------------
        # Device setup
        # --------------------------------------------------
        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")

        # --------------------------------------------------
        # Initialize components
        # --------------------------------------------------
        self._initialize_components()

        # --------------------------------------------------
        # Load pretrained weights
        # --------------------------------------------------
        self._load_pretrained_models()

    # ======================================================
    # Initialize Components
    # ======================================================
    def _initialize_components(self):

        # ---------------- PREPROCESSOR ----------------
        preprocess_config = self.config.get("preprocessing", {})
        self.preprocessor = DataPreprocessor(
            target_size=tuple(preprocess_config.get("target_size", [128, 128])),
            normalize=preprocess_config.get("normalize", True),
            augmentation_config=preprocess_config.get("augmentation", {})
        )

        # ---------------- HANDCRAFTED FEATURES ----------------
        features_config = self.config.get("features", {})
        self.handcrafted_extractor = HandcraftedFeatureExtractor(features_config)

        # ---------------- CNN EXTRACTOR ----------------
        model_config = self.config.get("model", {})

        cnn_weights_path = os.path.join(
            self.config.get("paths", {}).get("pretrained_models", "models/pretrained"),
            "cnn_extractor.pth",
        )
        use_imagenet_pretrained = model_config.get("pretrained", True) and not os.path.exists(cnn_weights_path)

        self.cnn_extractor = DenseNetFeatureExtractor(
            pretrained=use_imagenet_pretrained,
            feature_dim=1024
        ).to(self.device)

        self.cnn_extractor.eval()

        # ---------------- JPEG GHOST ----------------
        jpeg_config = self.config.get("jpeg_ghost", {})
        if jpeg_config.get("enabled", True):
            self.jpeg_ghost_detector = JPEGGhostDetector(
                quality_range=tuple(jpeg_config.get("quality_range", [40, 100])),
                quality_step=jpeg_config.get("quality_step", 5),
                color_space=jpeg_config.get("color_space", "YCbCr"),
                gaussian_filter_size=jpeg_config.get("gaussian_filter_size", 5),
                gaussian_sigma=jpeg_config.get("gaussian_sigma", 1.0)
            )
        else:
            self.jpeg_ghost_detector = None

        # ---------------- MULTI-CUE FUSION ----------------
        # ✅ NEW CLEAN INITIALIZATION
        self.fusion = MultiCueFusion(attention_dim=256).to(self.device)
        self.fusion.eval()

        # ---------------- CLASSIFIER ----------------
        self.classifier = ForgeryClassifier(
            input_dim=256,
            num_classes=model_config.get("num_classes", 2),
            dropout=model_config.get("dropout", 0.5)
        ).to(self.device)

        self.classifier.eval()

        # ---------------- EXPLAINABLE ----------------
        explainable_config = self.config.get("explainable", {})
        self.explainable_generator = ExplainableOutputGenerator(
            heatmap_method=explainable_config.get("heatmap_method", "gradient_weighted"),
            highlight_threshold=explainable_config.get("highlight_threshold", 0.7)
        )

    # ======================================================
    # Load Pretrained Models
    # ======================================================
    def _load_pretrained_models(self):

        paths_config = self.config.get("paths", {})
        models_path = paths_config.get("pretrained_models", "models/pretrained")

        # -------- CNN --------
        cnn_path = os.path.join(models_path, "cnn_extractor.pth")
        if os.path.exists(cnn_path):
            try:
                self.cnn_extractor.load_state_dict(
                    torch.load(cnn_path, map_location=self.device)
                )
                print(f"Loaded CNN extractor from {cnn_path}")
            except Exception as e:
                print(f"Warning: Could not load CNN extractor: {e}")

        # -------- CLASSIFIER --------
        classifier_path = os.path.join(models_path, "classifier.pth")
        if os.path.exists(classifier_path):
            try:
                self.classifier.load_state_dict(
                    torch.load(classifier_path, map_location=self.device)
                )
                print(f"Loaded classifier from {classifier_path}")
            except Exception as e:
                print(f"Warning: Could not load classifier: {e}")

        # -------- FUSION --------
        fusion_path = os.path.join(models_path, "fusion.pth")
        if os.path.exists(fusion_path):
            try:
                fusion_state = torch.load(fusion_path, map_location=self.device)

                # Backward compatibility: checkpoints may be saved from MultiCueFusion
                # (keys prefixed with fusion_net.) or directly from AttentionWeightedFusion.
                if any(key.startswith("fusion_net.") for key in fusion_state.keys()):
                    normalized_state = {
                        key.replace("fusion_net.", "", 1): value
                        for key, value in fusion_state.items()
                        if key.startswith("fusion_net.")
                    }
                else:
                    normalized_state = fusion_state

                target_state = self.fusion.fusion_net.state_dict()
                compatible_state = {
                    key: value
                    for key, value in normalized_state.items()
                    if key in target_state and target_state[key].shape == value.shape
                }

                self.fusion.fusion_net.load_state_dict(compatible_state, strict=False)
                print(
                    f"Loaded fusion from {fusion_path} "
                    f"({len(compatible_state)}/{len(target_state)} compatible tensors)"
                )
            except Exception as e:
                print(f"Warning: Could not load fusion: {e}")

    # ======================================================
    # Detection Pipeline
    # ======================================================
    def detect(self, image_path: str, return_explanation: bool = True) -> Dict:

        # -------- Preprocess --------
        image, metadata = self.preprocessor.preprocess(image_path)
        original_image = image.copy()

        # -------- Handcrafted --------
        handcrafted_features = self.handcrafted_extractor.extract_all(
            image, metadata
        )

        # -------- CNN --------
        image_tensor = torch.from_numpy(image).float()

        if len(image_tensor.shape) == 3:
            image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
        else:
            image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)

        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():
            cnn_features, activation_maps = self.cnn_extractor(
                image_tensor, return_maps=True
            )

        # -------- JPEG Ghost --------
        jpeg_ghost_map = None
        jpeg_ghost_info = None

        if self.jpeg_ghost_detector is not None:
            jpeg_ghost_map, jpeg_ghost_info = self.jpeg_ghost_detector.detect(image)

        # -------- Prepare Features --------
        prepared_features = self.fusion.prepare_features(
            cnn_features,
            handcrafted_features,
            jpeg_ghost_map
        )
        prepared_features = {
            key: value.to(self.device)
            for key, value in prepared_features.items()
        }

        # -------- Fusion --------
        with torch.no_grad():
            fused_features, attention_weights = self.fusion(prepared_features)

        # -------- Classification --------
        with torch.no_grad():
            logits = self.classifier(fused_features)
            probs = torch.softmax(logits, dim=1)

            prediction = torch.argmax(probs, dim=1).item()
            confidence = probs[0, prediction].item()

        result = {
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": {
                "genuine": probs[0, 0].item(),
                "manipulated": probs[0, 1].item()
            }
        }

        # -------- Explainability --------
        if return_explanation:
            explanation = self.explainable_generator.generate_explanation(
                image=original_image,
                prediction=prediction,
                confidence=confidence,
                feature_maps=handcrafted_features,
                jpeg_ghost_map=jpeg_ghost_map,
                jpeg_ghost_info=jpeg_ghost_info,
                metadata_analysis=handcrafted_features.get("metadata", {}),
                attention_weights=attention_weights
            )

            result["explanation"] = explanation

        return result

    # ======================================================
    # Save Models
    # ======================================================
    def save_models(self, output_dir: str = "models/pretrained"):

        os.makedirs(output_dir, exist_ok=True)

        torch.save(self.cnn_extractor.state_dict(),
                   os.path.join(output_dir, "cnn_extractor.pth"))

        torch.save(self.classifier.state_dict(),
                   os.path.join(output_dir, "classifier.pth"))

        torch.save(self.fusion.state_dict(),
                   os.path.join(output_dir, "fusion.pth"))

        print(f"Models saved to {output_dir}")
