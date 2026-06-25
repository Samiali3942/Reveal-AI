"""Explainable Output Generator for heatmaps and textual explanations."""
import numpy as np
import cv2
import torch
from typing import Dict, Tuple, List
from scipy.ndimage import gaussian_filter

class ExplainableOutputGenerator:
    """Generates heatmaps and textual explanations for detection results."""
    
    def __init__(self, heatmap_method='gradient_weighted', highlight_threshold=0.7):
        """
        Initialize explainable output generator.
        
        Args:
            heatmap_method: Method for generating heatmaps
            highlight_threshold: Threshold for highlighting suspicious regions
        """
        self.heatmap_method = heatmap_method
        self.highlight_threshold = highlight_threshold
    
    def generate_heatmap(self, image: np.ndarray,
                        feature_maps: Dict[str, np.ndarray],
                        jpeg_ghost_map: np.ndarray = None,
                        attention_weights: Dict = None) -> np.ndarray:
        """
        Generate combined heatmap from multiple feature maps.
        
        Args:
            image: Original image
            feature_maps: Dictionary of feature maps
            jpeg_ghost_map: JPEG ghost detection map
            attention_weights: Attention weights from fusion
            
        Returns:
            Combined heatmap
        """
        h, w = image.shape[:2] if len(image.shape) == 2 else image.shape[:2]
        
        # Initialize combined heatmap
        combined_heatmap = np.zeros((h, w))
        
        # Weight for each feature type
        weights = {
            'frequency': 0.2,
            'texture_noise': 0.2,
            'spatial': 0.2,
            'jpeg_ghost': 0.4
        }
        
        # Adjust weights based on attention if available
        if attention_weights:
            for key in weights:
                if key in attention_weights:
                    if isinstance(attention_weights[key], torch.Tensor):
                        attn_val = attention_weights[key].item() if attention_weights[key].numel() == 1 else attention_weights[key].mean().item()
                    else:
                        attn_val = attention_weights[key]
                    weights[key] *= (1 + attn_val)
        
        # Normalize weights
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}
        
        # Combine feature maps
        for key, feat_map in feature_maps.items():
            if key in weights:
                # Resize if needed
                if feat_map.shape[:2] != (h, w):
                    feat_map = cv2.resize(feat_map, (w, h), interpolation=cv2.INTER_LINEAR)
                combined_heatmap += feat_map * weights[key]
        
        # Add JPEG ghost map
        if jpeg_ghost_map is not None:
            if jpeg_ghost_map.shape[:2] != (h, w):
                jpeg_ghost_map = cv2.resize(jpeg_ghost_map, (w, h), interpolation=cv2.INTER_LINEAR)
            combined_heatmap += jpeg_ghost_map * weights.get('jpeg_ghost', 0.4)
        
        # Normalize
        if combined_heatmap.max() > 0:
            combined_heatmap = combined_heatmap / combined_heatmap.max()
        
        # Apply smoothing
        combined_heatmap = gaussian_filter(combined_heatmap, sigma=2.0)
        
        # Normalize again
        if combined_heatmap.max() > 0:
            combined_heatmap = combined_heatmap / combined_heatmap.max()
        
        return combined_heatmap
    
    def generate_textual_explanation(self, prediction: int, 
                                   confidence: float,
                                   feature_maps: Dict[str, np.ndarray],
                                   jpeg_ghost_info: Dict = None,
                                   metadata_analysis: Dict = None) -> str:
        """
        Generate textual explanation for detection result.
        
        Args:
            prediction: Prediction (0 = genuine, 1 = manipulated)
            confidence: Confidence score
            feature_maps: Dictionary of feature maps
            jpeg_ghost_info: JPEG ghost detection information
            metadata_analysis: Metadata analysis results
            
        Returns:
            Textual explanation string
        """
        explanations = []
        
        if prediction == 1:  # Manipulated
            explanations.append(f"Image detected as MANIPULATED with {confidence:.2%} confidence.")
            
            # Analyze which features contributed
            suspicious_features = []
            
            if 'frequency' in feature_maps:
                freq_max = feature_maps['frequency'].max()
                if freq_max > 0.6:
                    suspicious_features.append("compression inconsistency")
            
            if 'texture_noise' in feature_maps:
                texture_max = feature_maps['texture_noise'].max()
                if texture_max > 0.6:
                    suspicious_features.append("texture anomaly")
            
            if 'spatial' in feature_maps:
                spatial_max = feature_maps['spatial'].max()
                if spatial_max > 0.6:
                    suspicious_features.append("spatial inconsistency")
            
            if jpeg_ghost_info and len(jpeg_ghost_info.get('detected_regions', [])) > 0:
                regions = jpeg_ghost_info['detected_regions']
                explanations.append(f"JPEG ghost artifacts detected in {len(regions)} region(s).")
                for i, region in enumerate(regions[:3]):  # Top 3 regions
                    x, y, w, h = region['bbox']
                    explanations.append(f"  Region {i+1}: bbox=({x},{y},{w},{h}), confidence={region['confidence']:.2%}")
            
            if suspicious_features:
                explanations.append(f"Detected anomalies: {', '.join(suspicious_features)}.")
            
            if metadata_analysis and metadata_analysis.get('score', 1.0) < 0.9:
                inconsistencies = metadata_analysis.get('inconsistencies', [])
                if inconsistencies:
                    explanations.append(f"Metadata inconsistencies: {', '.join(inconsistencies)}.")
        else:  # Genuine
            explanations.append(f"Image appears GENUINE with {confidence:.2%} confidence.")
            explanations.append("No significant manipulation artifacts detected.")
        
        return " ".join(explanations)
    
    def overlay_heatmap(self, image: np.ndarray, heatmap: np.ndarray, 
                       alpha: float = 0.5) -> np.ndarray:
        """
        Overlay heatmap on original image.
        
        Args:
            image: Original image
            heatmap: Heatmap to overlay
            alpha: Transparency factor
            
        Returns:
            Image with overlaid heatmap
        """
        # Ensure image is in [0, 255] range
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
        
        # Convert heatmap to colormap
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Convert image to BGR if needed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif len(image.shape) == 3 and image.shape[2] == 3:
            # Assume RGB, convert to BGR
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Overlay
        overlaid = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlaid
    
    def generate_explanation(self, image: np.ndarray,
                           prediction: int,
                           confidence: float,
                           feature_maps: Dict[str, np.ndarray],
                           jpeg_ghost_map: np.ndarray = None,
                           jpeg_ghost_info: Dict = None,
                           metadata_analysis: Dict = None,
                           attention_weights: Dict = None) -> Dict:
        """
        Generate complete explainable output.
        
        Args:
            image: Original image
            prediction: Prediction result
            confidence: Confidence score
            feature_maps: Dictionary of feature maps
            jpeg_ghost_map: JPEG ghost detection map
            jpeg_ghost_info: JPEG ghost detection information
            metadata_analysis: Metadata analysis results
            attention_weights: Attention weights
            
        Returns:
            Dictionary containing heatmap, overlaid image, and textual explanation
        """
        # Generate heatmap
        heatmap = self.generate_heatmap(
            image, feature_maps, jpeg_ghost_map, attention_weights
        )
        
        # Overlay on image
        overlaid = self.overlay_heatmap(image, heatmap)
        
        # Generate textual explanation
        textual = self.generate_textual_explanation(
            prediction, confidence, feature_maps, 
            jpeg_ghost_info, metadata_analysis
        )
        
        return {
            'heatmap': heatmap,
            'overlaid_image': overlaid,
            'textual_explanation': textual,
            'prediction': prediction,
            'confidence': confidence,
            'suspicious_regions': self._extract_suspicious_regions(heatmap)
        }
    
    def _extract_suspicious_regions(self, heatmap: np.ndarray) -> List[Dict]:
        """Extract suspicious regions from heatmap."""
        binary_map = (heatmap > self.highlight_threshold).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        for contour in contours:
            if cv2.contourArea(contour) > 20:  # Filter small regions
                x, y, w, h = cv2.boundingRect(contour)
                regions.append({
                    'bbox': (x, y, w, h),
                    'area': cv2.contourArea(contour),
                    'confidence': float(np.mean(heatmap[y:y+h, x:x+w]))
                })
        
        return regions
