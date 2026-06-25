"""Evaluation module for model performance."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from typing import Dict, List, Tuple

class Evaluator:
    """Evaluates model performance on test datasets."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, 
                y_proba: np.ndarray = None) -> Dict[str, float]:
        """
        Evaluate predictions.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (for AUC)
            
        Returns:
            Dictionary of metric scores
        """
        results = {}
        
        # Accuracy
        results['accuracy'] = accuracy_score(y_true, y_pred)
        
        # Precision
        results['precision'] = precision_score(y_true, y_pred, zero_division=0)
        
        # Recall
        results['recall'] = recall_score(y_true, y_pred, zero_division=0)
        
        # F1 Score
        results['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
        
        # AUC
        if y_proba is not None:
            try:
                if len(np.unique(y_true)) > 1:  # Need both classes
                    results['auc'] = roc_auc_score(y_true, y_proba)
                else:
                    results['auc'] = 0.0
            except Exception as e:
                print(f"Warning: Could not compute AUC: {e}")
                results['auc'] = 0.0
        else:
            results['auc'] = 0.0
        
        return results
    
    def compute_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute ROC curve.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            
        Returns:
            Tuple of (fpr, tpr, thresholds)
        """
        if len(np.unique(y_true)) > 1:
            fpr, tpr, thresholds = roc_curve(y_true, y_proba)
            return fpr, tpr, thresholds
        else:
            return np.array([]), np.array([]), np.array([])
    
    def print_results(self, results: Dict[str, float], dataset_name: str = ""):
        """Print evaluation results."""
        print(f"\n{'='*50}")
        if dataset_name:
            print(f"Evaluation Results for {dataset_name}")
        else:
            print("Evaluation Results")
        print(f"{'='*50}")
        for metric, score in results.items():
            print(f"{metric.upper():15s}: {score:.4f}")
        print(f"{'='*50}\n")
    
    def ablation_study(self, results_dict: Dict[str, Dict[str, float]]):
        """
        Print ablation study results.
        
        Args:
            results_dict: Dictionary mapping configuration names to results
        """
        print(f"\n{'='*60}")
        print("Ablation Study Results")
        print(f"{'='*60}")
        print(f"{'Configuration':<30s} {'Accuracy':<10s} {'F1-Score':<10s} {'AUC':<10s}")
        print(f"{'-'*60}")
        
        for config_name, results in results_dict.items():
            print(f"{config_name:<30s} {results.get('accuracy', 0):<10.4f} "
                  f"{results.get('f1_score', 0):<10.4f} {results.get('auc', 0):<10.4f}")
        print(f"{'='*60}\n")
