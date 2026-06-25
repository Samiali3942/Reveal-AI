"""CNN-based feature extraction using DenseNet-121."""
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
import numpy as np
from typing import Tuple, Optional

class DenseNetFeatureExtractor(nn.Module):
    """DenseNet-121 based feature extractor."""
    
    def __init__(self, pretrained=True, feature_dim=1024):
        """
        Initialize DenseNet feature extractor.
        
        Args:
            pretrained: Whether to use pretrained weights
            feature_dim: Output feature dimension
        """
        super(DenseNetFeatureExtractor, self).__init__()
        
        # Load DenseNet-121 with robust fallback for offline environments.
        if pretrained:
            try:
                densenet = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
            except Exception as exc:
                print(f"Warning: Could not load ImageNet weights ({exc}). Falling back to random initialization.")
                densenet = models.densenet121(weights=None)
        else:
            densenet = models.densenet121(weights=None)
        
        # Remove the classifier, keep feature extractor
        self.features = densenet.features
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Feature projection
        self.feature_proj = nn.Linear(1024, feature_dim)
        
        # Activation map extractor (for explainability)
        self.activation_maps = None
    
    def forward(self, x: torch.Tensor, return_maps: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Extract features from input.
        
        Args:
            x: Input tensor (B, C, H, W)
            return_maps: Whether to return activation maps
            
        Returns:
            Tuple of (features, activation_maps)
        """
        # Extract features
        features = self.features(x)
        
        # Store for activation maps
        if return_maps:
            self.activation_maps = features.detach()
        
        # Global pooling
        pooled = self.global_pool(features)
        pooled = pooled.view(pooled.size(0), -1)
        
        # Project to feature dimension
        projected = self.feature_proj(pooled)
        
        return projected, self.activation_maps if return_maps else None
    
    def get_activation_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Get activation maps for explainability."""
        with torch.no_grad():
            features = self.features(x)
            # Return the last feature map before pooling
            return features


class HybridFeatureExtractor(nn.Module):
    """Hybrid extractor combining CNN and handcrafted features."""
    
    def __init__(self, cnn_extractor: DenseNetFeatureExtractor, 
                 handcrafted_feature_dim: int = 256):
        """
        Initialize hybrid feature extractor.
        
        Args:
            cnn_extractor: CNN feature extractor
            handcrafted_feature_dim: Dimension for handcrafted features
        """
        super(HybridFeatureExtractor, self).__init__()
        self.cnn_extractor = cnn_extractor
        
        # Projection for handcrafted features
        self.handcrafted_proj = nn.Sequential(
            nn.Linear(handcrafted_feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64)
        )
    
    def forward(self, x_cnn: torch.Tensor, 
                handcrafted_features: dict,
                return_maps: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Extract hybrid features.
        
        Args:
            x_cnn: CNN input tensor
            handcrafted_features: Dictionary of handcrafted feature maps
            return_maps: Whether to return activation maps
            
        Returns:
            Tuple of (features, activation_maps)
        """
        # CNN features
        cnn_feat, cnn_maps = self.cnn_extractor(x_cnn, return_maps)
        
        # Process handcrafted features
        # Flatten and concatenate handcrafted feature maps
        hc_list = []
        for key, feat_map in handcrafted_features.items():
            if isinstance(feat_map, np.ndarray):
                # Convert to tensor and flatten
                feat_tensor = torch.from_numpy(feat_map).float()
                if len(feat_tensor.shape) == 2:
                    feat_tensor = feat_tensor.unsqueeze(0)  # Add channel dim
                hc_list.append(feat_tensor.flatten())
        
        if hc_list:
            hc_concat = torch.cat(hc_list, dim=0)
            # Pad or truncate to fixed dimension
            target_dim = 256
            if hc_concat.size(0) < target_dim:
                padding = torch.zeros(target_dim - hc_concat.size(0))
                hc_concat = torch.cat([hc_concat, padding])
            elif hc_concat.size(0) > target_dim:
                hc_concat = hc_concat[:target_dim]
            
            hc_projected = self.handcrafted_proj(hc_concat.unsqueeze(0))
        else:
            hc_projected = torch.zeros(1, 64)
        
        # Combine features
        combined = torch.cat([cnn_feat, hc_projected], dim=1)
        
        return combined, cnn_maps


def load_pretrained_extractor(model_path: Optional[str] = None) -> DenseNetFeatureExtractor:
    """
    Load pretrained feature extractor.
    
    Args:
        model_path: Path to pretrained model weights (optional)
        
    Returns:
        Loaded feature extractor
    """
    extractor = DenseNetFeatureExtractor(pretrained=True)
    
    if model_path:
        try:
            state_dict = torch.load(model_path, map_location='cpu')
            extractor.load_state_dict(state_dict)
            print(f"Loaded pretrained weights from {model_path}")
        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}")
            print("Using ImageNet pretrained weights instead")
    
    return extractor
