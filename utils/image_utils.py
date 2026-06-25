"""Image utility functions."""
import numpy as np
import cv2
from PIL import Image
import hashlib

def compute_image_hash(image_path):
    """Compute hash-based ID for an image."""
    with open(image_path, 'rb') as f:
        image_bytes = f.read()
    return hashlib.md5(image_bytes).hexdigest()

def load_image(image_path):
    """Load image from path."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    return img

def rgb_to_ycbcr(image):
    """Convert RGB image to YCbCr color space."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)

def ycbcr_to_rgb(image):
    """Convert YCbCr image to RGB color space."""
    return cv2.cvtColor(image, cv2.COLOR_YCrCb2RGB)
