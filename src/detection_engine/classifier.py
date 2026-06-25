"""Classification module for forgery detection."""
import torch
import torch.nn as nn
from typing import Tuple, Dict

class ForgeryClassifier(nn.Module):
    """Binary classifier for image forgery detection."""
    
    def __init__(self, input_dim: int, num_classes: int = 2, dropout: float = 0.5):
        """
        Initialize classifier.
        
        Args:
            input_dim: Input feature dimension
            num_classes: Number of output classes (2 for binary)
            dropout: Dropout rate
        """
        super(ForgeryClassifier, self).__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Classify input features.
        
        Args:
            features: Input feature tensor (B, D)
            
        Returns:
            Logits tensor (B, num_classes)
        """
        return self.classifier(features)
    
    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        """Get probability predictions."""
        logits = self.forward(features)
        return torch.softmax(logits, dim=1)
    
    def predict(self, features: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Get binary predictions.
        
        Args:
            features: Input features
            threshold: Classification threshold
            
        Returns:
            Binary predictions (0 = genuine, 1 = manipulated)
        """
        probs = self.predict_proba(features)
        return (probs[:, 1] > threshold).long()
