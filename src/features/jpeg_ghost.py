"""JPEG Ghost Detection Module."""
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim
from scipy.ndimage import gaussian_filter
from typing import Tuple

class JPEGGhostDetector:
    """Detects JPEG ghost artifacts for tampering localization."""
    
    def __init__(self, quality_range=(40, 100), quality_step=5, 
                 color_space='YCbCr', gaussian_filter_size=5, gaussian_sigma=1.0):
        """
        Initialize JPEG Ghost Detector.
        
        Args:
            quality_range: Range of JPEG quality values to test (min, max)
            quality_step: Step size for quality values
            color_space: Color space for analysis ('YCbCr' or 'RGB')
            gaussian_filter_size: Size of Gaussian filter for smoothing
            gaussian_sigma: Sigma for Gaussian filter
        """
        self.quality_range = quality_range
        self.quality_step = quality_step
        self.color_space = color_space
        self.gaussian_filter_size = gaussian_filter_size
        self.gaussian_sigma = gaussian_sigma
    
    def detect(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Detect JPEG ghost artifacts.
        
        Args:
            image: Input image (H, W, C) in range [0, 1]
            
        Returns:
            Tuple of (ghost_heatmap, detection_info)
        """
        # Convert to uint8 for JPEG compression
        if image.max() <= 1.0:
            image_uint8 = (image * 255).astype(np.uint8)
        else:
            image_uint8 = image.astype(np.uint8)
        
        # Convert to YCbCr if specified
        if self.color_space == 'YCbCr':
            if len(image_uint8.shape) == 3:
                image_uint8 = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2YCrCb)
            # Use only luminance channel
            if len(image_uint8.shape) == 3:
                image_uint8 = image_uint8[:, :, 0]
        
        # Original image for comparison
        original = image_uint8.copy().astype(np.float32)
        
        # Initialize ghost map
        h, w = original.shape[:2]
        ghost_map = np.zeros((h, w))
        best_quality = np.zeros((h, w))
        
        # Test different quality levels
        qualities = range(self.quality_range[0], 
                         self.quality_range[1] + 1, 
                         self.quality_step)
        
        min_ssim_map = np.ones((h, w)) * np.inf
        min_ssd_map = np.ones((h, w)) * np.inf
        
        for quality in qualities:
            # Recompress image at this quality
            # Encode to JPEG
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            result, encimg = cv2.imencode('.jpg', image_uint8, encode_param)
            
            if not result:
                continue
            
            # Decode back
            recompressed = cv2.imdecode(encimg, cv2.IMREAD_GRAYSCALE if len(image_uint8.shape) == 2 else cv2.IMREAD_COLOR)
            
            if recompressed is None:
                continue
            
            # Convert to same format
            if len(recompressed.shape) == 3 and self.color_space == 'YCbCr':
                recompressed = cv2.cvtColor(recompressed, cv2.COLOR_RGB2YCrCb)[:, :, 0]
            elif len(recompressed.shape) == 3:
                recompressed = cv2.cvtColor(recompressed, cv2.COLOR_RGB2GRAY)
            
            recompressed = recompressed.astype(np.float32)
            
            # Compute SSIM and SSD
            # For efficiency, compute block-wise
            block_size = 8
            for i in range(0, h - block_size, block_size):
                for j in range(0, w - block_size, block_size):
                    orig_block = original[i:i+block_size, j:j+block_size]
                    recomp_block = recompressed[i:i+block_size, j:j+block_size]
                    
                    # SSIM
                    ssim_val = ssim(orig_block, recomp_block, data_range=255)
                    
                    # SSD
                    ssd_val = np.sum((orig_block - recomp_block) ** 2)
                    
                    # Update if this quality shows better match (ghost artifact)
                    # Lower SSIM or higher SSD indicates tampering
                    if ssim_val < min_ssim_map[i, j] or ssd_val > min_ssd_map[i, j]:
                        min_ssim_map[i, j] = ssim_val
                        min_ssd_map[i, j] = ssd_val
                        best_quality[i, j] = quality
                        
                        # Ghost artifact strength
                        ghost_strength = (1 - ssim_val) * (ssd_val / (block_size ** 2))
                        ghost_map[i:i+block_size, j:j+block_size] = np.maximum(
                            ghost_map[i:i+block_size, j:j+block_size],
                            ghost_strength
                        )
        
        # Normalize ghost map
        if ghost_map.max() > 0:
            ghost_map = ghost_map / ghost_map.max()
        
        # Apply Gaussian filtering to reduce false positives
        ghost_map_smooth = gaussian_filter(ghost_map, 
                                          sigma=self.gaussian_sigma,
                                          mode='reflect')
        
        # Normalize again after filtering
        if ghost_map_smooth.max() > 0:
            ghost_map_smooth = ghost_map_smooth / ghost_map_smooth.max()
        
        detection_info = {
            'ghost_map': ghost_map_smooth,
            'best_quality_map': best_quality,
            'min_ssim': min_ssim_map,
            'min_ssd': min_ssd_map,
            'detected_regions': self._extract_regions(ghost_map_smooth)
        }
        
        return ghost_map_smooth, detection_info
    
    def _extract_regions(self, ghost_map: np.ndarray, threshold: float = 0.5) -> list:
        """Extract suspicious regions from ghost map."""
        binary_map = (ghost_map > threshold).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        for contour in contours:
            if cv2.contourArea(contour) > 10:  # Filter small regions
                x, y, w, h = cv2.boundingRect(contour)
                regions.append({
                    'bbox': (x, y, w, h),
                    'area': cv2.contourArea(contour),
                    'confidence': float(np.mean(ghost_map[y:y+h, x:x+w]))
                })
        
        return regions
