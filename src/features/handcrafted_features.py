"""Handcrafted forensic feature extractors."""
import numpy as np
import cv2
from scipy import ndimage
from scipy.fft import dct, idct
from typing import Dict, Tuple

class FrequencyAnalyzer:
    """Frequency domain analysis for JPEG compression artifacts."""
    
    def __init__(self, dct_block_size=8):
        self.dct_block_size = dct_block_size
    
    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract frequency domain features.
        
        Args:
            image: Input image (H, W, C) in range [0, 1]
            
        Returns:
            Frequency feature map
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (image * 255).astype(np.uint8)
        
        gray = gray.astype(np.float32)
        h, w = gray.shape
        
        # Ensure dimensions are multiples of block size
        h_pad = ((h // self.dct_block_size) + 1) * self.dct_block_size - h
        w_pad = ((w // self.dct_block_size) + 1) * self.dct_block_size - w
        gray = np.pad(gray, ((0, h_pad), (0, w_pad)), mode='reflect')
        
        # Compute DCT for each block
        feature_map = np.zeros_like(gray)
        
        for i in range(0, gray.shape[0], self.dct_block_size):
            for j in range(0, gray.shape[1], self.dct_block_size):
                block = gray[i:i+self.dct_block_size, j:j+self.dct_block_size]
                dct_block = dct(dct(block, axis=0, norm='ortho'), axis=1, norm='ortho')
                
                # Analyze quantization noise and inconsistencies
                # High frequency components should be near zero for natural images
                high_freq = np.abs(dct_block[4:, 4:])
                feature_map[i:i+self.dct_block_size, j:j+self.dct_block_size] = np.mean(high_freq)
        
        # Remove padding
        feature_map = feature_map[:h, :w]
        
        return feature_map / (np.max(feature_map) + 1e-8)  # Normalize


class TextureNoiseAnalyzer:
    """Texture and noise residual analysis."""
    
    def __init__(self, filter_size=3):
        self.filter_size = filter_size
    
    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract texture-noise features.
        
        Args:
            image: Input image (H, W, C) in range [0, 1]
            
        Returns:
            Texture-noise feature map
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (image * 255).astype(np.uint8)
        
        gray = gray.astype(np.float32)
        
        # High-pass filter to extract residuals
        kernel = np.array([[-1, -1, -1],
                          [-1,  8, -1],
                          [-1, -1, -1]]) / 9.0
        
        residual = cv2.filter2D(gray, -1, kernel)
        
        # Compute local variance as texture measure
        kernel_var = np.ones((self.filter_size, self.filter_size)) / (self.filter_size ** 2)
        local_mean = cv2.filter2D(gray, -1, kernel_var)
        local_var = cv2.filter2D((gray - local_mean) ** 2, -1, kernel_var)
        
        # Combine residual and variance
        feature_map = np.abs(residual) * (1 + local_var / (np.max(local_var) + 1e-8))
        
        return feature_map / (np.max(feature_map) + 1e-8)  # Normalize


class SpatialConsistencyAnalyzer:
    """Spatial consistency and geometric coherence analysis."""
    
    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract spatial consistency features.
        
        Args:
            image: Input image (H, W, C) in range [0, 1]
            
        Returns:
            Spatial consistency feature map
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (image * 255).astype(np.uint8)
        
        gray = gray.astype(np.float32)
        
        # Edge detection
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        
        # Compute gradient magnitude
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
        
        # Detect abnormal edges (potential compositing artifacts)
        # Look for edges that don't align with natural gradients
        edge_consistency = np.zeros_like(gray)
        edge_mask = edges > 0
        
        # Check gradient consistency around edges
        for i in range(1, gray.shape[0] - 1):
            for j in range(1, gray.shape[1] - 1):
                if edge_mask[i, j]:
                    # Check if gradient is consistent in neighborhood
                    local_grad = gradient_mag[i-1:i+2, j-1:j+2]
                    consistency = np.std(local_grad)
                    edge_consistency[i, j] = consistency
        
        # Normalize
        feature_map = edge_consistency
        if np.max(feature_map) > 0:
            feature_map = feature_map / np.max(feature_map)
        
        return feature_map


class MetadataAnalyzer:
    """Metadata consistency analysis."""
    
    def extract(self, metadata: Dict) -> Dict:
        """
        Analyze metadata for inconsistencies.
        
        Args:
            metadata: Metadata dictionary from preprocessor
            
        Returns:
            Dictionary of metadata analysis results
        """
        analysis = {
            'has_exif': len(metadata.get('exif', {})) > 0,
            'inconsistencies': [],
            'score': 1.0  # 1.0 = no issues, lower = more suspicious
        }
        
        exif = metadata.get('exif', {})
        
        # Check for common inconsistencies
        if 'DateTime' in exif and 'DateTimeOriginal' in exif:
            if exif['DateTime'] != exif['DateTimeOriginal']:
                analysis['inconsistencies'].append('DateTime mismatch')
                analysis['score'] *= 0.8
        
        # Check for missing common fields
        expected_fields = ['Make', 'Model', 'DateTime']
        missing_fields = [f for f in expected_fields if f not in exif]
        if missing_fields:
            analysis['inconsistencies'].append(f'Missing fields: {missing_fields}')
            analysis['score'] *= 0.9
        
        # Check GPS coordinates consistency (if present)
        if 'GPSInfo' in exif:
            # Additional validation could be added here
            pass
        
        return analysis


class HandcraftedFeatureExtractor:
    """Main extractor for all handcrafted features."""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.frequency_analyzer = FrequencyAnalyzer(
            dct_block_size=self.config.get('dct_block_size', 8)
        )
        self.texture_analyzer = TextureNoiseAnalyzer(
            filter_size=self.config.get('high_pass_filter_size', 3)
        )
        self.spatial_analyzer = SpatialConsistencyAnalyzer()
        self.metadata_analyzer = MetadataAnalyzer()
    
    def extract_all(self, image: np.ndarray, metadata: Dict) -> Dict:
        """
        Extract all handcrafted features.
        
        Args:
            image: Preprocessed image
            metadata: Image metadata
            
        Returns:
            Dictionary of all feature maps
        """
        features = {}
        
        if self.config.get('frequency_analysis', {}).get('enabled', True):
            features['frequency'] = self.frequency_analyzer.extract(image)
        
        if self.config.get('texture_noise', {}).get('enabled', True):
            features['texture_noise'] = self.texture_analyzer.extract(image)
        
        if self.config.get('spatial_consistency', {}).get('enabled', True):
            features['spatial'] = self.spatial_analyzer.extract(image)
        
        if self.config.get('metadata', {}).get('enabled', True):
            features['metadata'] = self.metadata_analyzer.extract(metadata)
        
        return features
