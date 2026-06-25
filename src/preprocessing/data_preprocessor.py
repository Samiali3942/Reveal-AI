"""Data preprocessing pipeline for image forgery detection."""
import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
import os
from pathlib import Path
from typing import Dict, Tuple, Optional
import json

class DataPreprocessor:
    """Handles image preprocessing, augmentation, and metadata extraction."""
    
    def __init__(self, target_size=(128, 128), normalize=True, augmentation_config=None):
        """
        Initialize preprocessor.
        
        Args:
            target_size: Target image size (height, width)
            normalize: Whether to normalize pixel values to [0, 1]
            augmentation_config: Configuration dict for augmentation
        """
        self.target_size = target_size
        self.normalize = normalize
        self.augmentation_config = augmentation_config or {}
    
    def preprocess(self, image_path: str, apply_augmentation: bool = False) -> Tuple[np.ndarray, Dict]:
        """
        Preprocess a single image.
        
        Args:
            image_path: Path to input image
            apply_augmentation: Whether to apply data augmentation
            
        Returns:
            Tuple of (preprocessed_image, metadata_dict)
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Extract metadata before any processing
        metadata = self.extract_metadata(image_path)
        
        # Resize
        image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)
        
        # Apply augmentation if requested
        if apply_augmentation and self.augmentation_config.get('enabled', False):
            image = self.apply_augmentation(image)
        
        # Normalize
        if self.normalize:
            image = image.astype(np.float32) / 255.0
        
        # Validate image
        if np.isnan(image).any() or np.isinf(image).any():
            raise ValueError(f"Invalid image data after preprocessing: {image_path}")
        
        return image, metadata
    
    def extract_metadata(self, image_path: str) -> Dict:
        """Extract EXIF metadata from image."""
        metadata = {
            'path': image_path,
            'exif': {}
        }
        
        try:
            with Image.open(image_path) as img:
                exifdata = img.getexif()
                
                if exifdata is not None:
                    for tag_id, value in exifdata.items():
                        tag = TAGS.get(tag_id, tag_id)
                        metadata['exif'][tag] = str(value)
                
                # Get basic image info
                metadata['size'] = img.size
                metadata['mode'] = img.mode
                metadata['format'] = img.format
                
        except Exception as e:
            print(f"Warning: Could not extract metadata from {image_path}: {e}")
        
        return metadata
    
    def apply_augmentation(self, image: np.ndarray) -> np.ndarray:
        """Apply data augmentation techniques."""
        config = self.augmentation_config
        
        # Horizontal flip
        if config.get('horizontal_flip', False) and np.random.rand() > 0.5:
            image = np.fliplr(image)
        
        # Random rotation
        if config.get('rotation_range', 0) > 0:
            angle = np.random.uniform(-config['rotation_range'], config['rotation_range'])
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # Contrast adjustment
        if config.get('contrast_adjustment', False):
            alpha = np.random.uniform(0.8, 1.2)  # Contrast control
            beta = np.random.uniform(-10, 10)    # Brightness control
            image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
            image = image.astype(np.float32)
        
        # Gaussian noise
        if config.get('gaussian_noise', False):
            noise_std = config.get('noise_std', 0.01)
            noise = np.random.normal(0, noise_std * 255, image.shape)
            image = np.clip(image + noise, 0, 255)
        
        return image
    
    def batch_preprocess(self, image_paths: list, apply_augmentation: bool = False) -> Tuple[list, list]:
        """Preprocess multiple images."""
        preprocessed_images = []
        metadata_list = []
        
        for path in image_paths:
            try:
                img, meta = self.preprocess(path, apply_augmentation)
                preprocessed_images.append(img)
                metadata_list.append(meta)
            except Exception as e:
                print(f"Error preprocessing {path}: {e}")
                continue
        
        return preprocessed_images, metadata_list
    
    def save_preprocessed(self, image: np.ndarray, output_path: str):
        """Save preprocessed image."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        if self.normalize:
            # Denormalize for saving
            image = (image * 255).astype(np.uint8)
        
        cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
