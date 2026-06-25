"""
Example usage of the Image Forgery Detection System.

This script demonstrates how to use the detection engine programmatically.
"""

from src.detection_engine.detection_engine import DetectionEngine
from src.continual_learning.feedback_system import FeedbackCollector
import cv2
import numpy as np

def example_detection():
    """Example: Basic detection."""
    print("="*60)
    print("Example 1: Basic Detection")
    print("="*60)
    
    # Initialize detection engine
    engine = DetectionEngine(config_path="config/config.yaml")
    
    # Detect forgery in an image
    image_path = "data/raw/test_image.jpg"  # Replace with your image path
    
    try:
        result = engine.detect(image_path, return_explanation=True)
        
        # Print results
        print(f"\nPrediction: {'MANIPULATED' if result['prediction'] == 1 else 'GENUINE'}")
        print(f"Confidence: {result['confidence']:.2%}")
        
        if 'explanation' in result:
            print(f"\nExplanation:")
            print(result['explanation']['textual_explanation'])
            
            # Save visualization
            cv2.imwrite("output/example_heatmap.png", 
                       (result['explanation']['heatmap'] * 255).astype('uint8'))
            print("\nHeatmap saved to output/example_heatmap.png")
    
    except FileNotFoundError:
        print(f"Image not found: {image_path}")
        print("Please provide a valid image path.")


def example_with_feedback():
    """Example: Detection with user feedback."""
    print("\n" + "="*60)
    print("Example 2: Detection with User Feedback")
    print("="*60)
    
    # Initialize components
    engine = DetectionEngine()
    feedback_collector = FeedbackCollector()
    
    image_path = "data/raw/test_image.jpg"  # Replace with your image path
    
    try:
        # Detect
        result = engine.detect(image_path, return_explanation=True)
        
        print(f"Model Prediction: {'MANIPULATED' if result['prediction'] == 1 else 'GENUINE'}")
        print(f"Confidence: {result['confidence']:.2%}")
        
        # Simulate user feedback (in real usage, get from user interface)
        user_label = 0  # 0 = genuine, 1 = manipulated
        print(f"\nUser Feedback: {'MANIPULATED' if user_label == 1 else 'GENUINE'}")
        
        # Collect feedback
        feedback_collector.add_feedback(
            image_path=image_path,
            user_label=user_label,
            prediction=result['prediction'],
            confidence=result['confidence'],
            explanation=result.get('explanation', {}),
            metadata={}
        )
        
        print("Feedback collected and saved.")
        
        # Check for disagreements
        disagreements = feedback_collector.get_disagreements()
        print(f"Total disagreements: {len(disagreements)}")
    
    except FileNotFoundError:
        print(f"Image not found: {image_path}")


def example_batch_processing():
    """Example: Process multiple images."""
    print("\n" + "="*60)
    print("Example 3: Batch Processing")
    print("="*60)
    
    engine = DetectionEngine()
    
    # List of image paths
    image_paths = [
        "data/raw/image1.jpg",
        "data/raw/image2.jpg",
        "data/raw/image3.jpg"
    ]
    
    results = []
    for image_path in image_paths:
        try:
            result = engine.detect(image_path, return_explanation=False)
            results.append({
                'path': image_path,
                'prediction': result['prediction'],
                'confidence': result['confidence']
            })
            print(f"{image_path}: {'MANIPULATED' if result['prediction'] == 1 else 'GENUINE'} "
                  f"({result['confidence']:.2%})")
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
    
    print(f"\nProcessed {len(results)} images.")


def example_custom_configuration():
    """Example: Using custom configuration."""
    print("\n" + "="*60)
    print("Example 4: Custom Configuration")
    print("="*60)
    
    # You can modify config/config.yaml or create a custom one
    # Then load it:
    engine = DetectionEngine(config_path="config/config.yaml")
    
    # Or modify settings programmatically (after initialization)
    # Note: Some settings require reinitialization
    
    print("Using custom configuration.")
    print("Modify config/config.yaml to customize behavior.")


if __name__ == "__main__":
    print("Image Forgery Detection System - Example Usage\n")
    
    # Run examples
    example_detection()
    # example_with_feedback()
    # example_batch_processing()
    # example_custom_configuration()
    
    print("\n" + "="*60)
    print("Examples completed!")
    print("="*60)
    print("\nNote: Update image paths in the examples to use your own images.")
