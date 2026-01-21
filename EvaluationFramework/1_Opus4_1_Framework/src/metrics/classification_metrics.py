"""
Classification Metrics - Core classification metric calculations
===============================================================
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)
import logging


class ClassificationMetrics:
    """
    Core classification metrics calculation class.
    
    Provides standardized methods for calculating various classification
    metrics with proper error handling and validation.
    """
    
    def __init__(self):
        """Initialize classification metrics calculator."""
        self.logger = logging.getLogger(__name__)
    
    def calculate_basic_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                              average: str = 'macro') -> Dict[str, float]:
        """
        Calculate basic classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            average: Averaging strategy for multi-class
            
        Returns:
            Dictionary of basic metrics
        """
        try:
            metrics = {
                'accuracy': accuracy_score(y_true, y_pred),
                'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
                'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
                'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0)
            }
            print(metrics)
            return metrics
        except Exception as e:
            self.logger.error(f"Error calculating basic metrics: {e}")
            raise
    
    def calculate_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                                 labels: Optional[List] = None) -> Dict[str, Union[np.ndarray, List]]:
        """
        Calculate confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Label order for confusion matrix
            
        Returns:
            Dictionary containing confusion matrix and metadata
        """
        try:
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            
            if labels is None:
                labels = np.unique(np.concatenate([y_true, y_pred]))
            
            return {
                'matrix': cm,
                'labels': labels,
                'normalized': cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            }
        except Exception as e:
            self.logger.error(f"Error calculating confusion matrix: {e}")
            raise
    
    def calculate_roc_metrics(self, y_true: np.ndarray, y_proba: np.ndarray,
                            pos_label: Union[int, str] = 1) -> Dict[str, Union[float, np.ndarray]]:
        """
        Calculate ROC-related metrics.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            pos_label: Label of positive class
            
        Returns:
            Dictionary containing ROC AUC and curve data
        """
        try:
            # ROC AUC
            auc_score = roc_auc_score(y_true, y_proba)
            
            # ROC Curve
            fpr, tpr, thresholds = roc_curve(y_true, y_proba, pos_label=pos_label)
            
            return {
                'auc': auc_score,
                'fpr': fpr,
                'tpr': tpr,
                'thresholds': thresholds
            }
        except Exception as e:
            self.logger.error(f"Error calculating ROC metrics: {e}")
            raise
    
    def calculate_precision_recall_metrics(self, y_true: np.ndarray, y_proba: np.ndarray,
                                         pos_label: Union[int, str] = 1) -> Dict[str, Union[float, np.ndarray]]:
        """
        Calculate precision-recall metrics.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            pos_label: Label of positive class
            
        Returns:
            Dictionary containing PR AUC and curve data
        """
        try:
            # Precision-Recall curve
            precision, recall, thresholds = precision_recall_curve(y_true, y_proba, pos_label=pos_label)
            
            # Average Precision (PR AUC)
            from sklearn.metrics import average_precision_score
            ap_score = average_precision_score(y_true, y_proba)
            
            return {
                'average_precision': ap_score,
                'precision': precision,
                'recall': recall,
                'thresholds': thresholds
            }
        except Exception as e:
            self.logger.error(f"Error calculating precision-recall metrics: {e}")
            raise
    
    def calculate_multiclass_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate multi-class specific metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary of multi-class metrics
        """
        try:
            from sklearn.metrics import cohen_kappa_score, matthews_corrcoef
            
            metrics = {
                'cohen_kappa': cohen_kappa_score(y_true, y_pred),
                'matthews_corrcoef': matthews_corrcoef(y_true, y_pred)
            }
            return metrics
        except Exception as e:
            self.logger.error(f"Error calculating multiclass metrics: {e}")
            raise
    
    def calculate_class_wise_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   labels: Optional[List] = None) -> Dict[str, Dict]:
        """
        Calculate per-class metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Class labels
            
        Returns:
            Dictionary of per-class metrics
        """
        try:
            report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
            
            # Extract class-wise metrics
            class_metrics = {}
            for key, value in report.items():
                if key not in ['accuracy', 'macro avg', 'weighted avg', 'micro avg']:
                    class_metrics[str(key)] = value
            
            return class_metrics
        except Exception as e:
            self.logger.error(f"Error calculating class-wise metrics: {e}")
            raise
    
    def calculate_threshold_metrics(self, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
        """
        Calculate optimal threshold-based metrics.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            
        Returns:
            Dictionary containing optimal thresholds and associated metrics
        """
        try:
            # Precision-Recall curve for F1 optimization
            precision, recall, pr_thresholds = precision_recall_curve(y_true, y_proba)
            
            # Calculate F1 scores for each threshold
            f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-10)
            
            # Find optimal threshold
            optimal_idx = np.argmax(f1_scores)
            optimal_threshold = pr_thresholds[optimal_idx]
            optimal_f1 = f1_scores[optimal_idx]
            
            # ROC curve for Youden's J statistic
            fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)
            j_scores = tpr - fpr
            youden_idx = np.argmax(j_scores)
            youden_threshold = roc_thresholds[youden_idx]
            youden_j = j_scores[youden_idx]
            
            return {
                'optimal_f1_threshold': optimal_threshold,
                'optimal_f1_score': optimal_f1,
                'youden_threshold': youden_threshold,
                'youden_j_statistic': youden_j
            }
        except Exception as e:
            self.logger.error(f"Error calculating threshold metrics: {e}")
            raise
    
    def calculate_probabilistic_metrics(self, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
        """
        Calculate probabilistic metrics.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            
        Returns:
            Dictionary of probabilistic metrics
        """
        try:
            from sklearn.metrics import log_loss, brier_score_loss
            
            metrics = {}
            
            # Log loss
            try:
                metrics['log_loss'] = log_loss(y_true, y_proba)
            except Exception:
                self.logger.warning("Could not calculate log loss")
            
            # Brier score (for binary classification)
            if len(np.unique(y_true)) == 2:
                try:
                    # For binary classification, use positive class probabilities
                    if y_proba.ndim > 1 and y_proba.shape[1] > 1:
                        y_prob_pos = y_proba[:, 1]
                    else:
                        y_prob_pos = y_proba.ravel()
                    
                    metrics['brier_score'] = brier_score_loss(y_true, y_prob_pos)
                except Exception:
                    self.logger.warning("Could not calculate Brier score")
            
            return metrics
        except Exception as e:
            self.logger.error(f"Error calculating probabilistic metrics: {e}")
            raise
    
    def calculate_imbalanced_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Union[float, Dict]]:
        """
        Calculate metrics for imbalanced datasets.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary of imbalanced dataset metrics
        """
        try:
            from sklearn.metrics import balanced_accuracy_score
            
            metrics = {}
            
            # Balanced accuracy
            metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
            
            # Class distribution
            unique, counts = np.unique(y_true, return_counts=True)
            class_distribution = dict(zip(unique, counts))
            metrics['class_distribution'] = class_distribution
            
            # Imbalance ratio
            if len(counts) > 1:
                metrics['imbalance_ratio'] = max(counts) / min(counts)
            
            # G-mean for binary classification
            if len(unique) == 2:
                cm = confusion_matrix(y_true, y_pred)
                if cm.shape == (2, 2):
                    tn, fp, fn, tp = cm.ravel()
                    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                    metrics['g_mean'] = np.sqrt(sensitivity * specificity)
            
            return metrics
        except Exception as e:
            self.logger.error(f"Error calculating imbalanced metrics: {e}")
            raise
    
    def calculate_confidence_intervals(self, y_true: np.ndarray, y_pred: np.ndarray,
                                    confidence_level: float = 0.95) -> Dict[str, Dict[str, float]]:
        """
        Calculate confidence intervals for key metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            confidence_level: Confidence level for intervals
            
        Returns:
            Dictionary containing confidence intervals
        """
        try:
            n = len(y_true)
            
            # Z-score for confidence level
            if confidence_level == 0.95:
                z_score = 1.96
            elif confidence_level == 0.99:
                z_score = 2.576
            else:
                from scipy import stats
                z_score = stats.norm.ppf((1 + confidence_level) / 2)
            
            # Accuracy confidence interval (Wilson score interval)
            accuracy = accuracy_score(y_true, y_pred)
            
            ci_lower = (accuracy + z_score**2/(2*n) - z_score * 
                       np.sqrt(accuracy*(1-accuracy)/n + z_score**2/(4*n**2))) / \
                       (1 + z_score**2/n)
            ci_upper = (accuracy + z_score**2/(2*n) + z_score * 
                       np.sqrt(accuracy*(1-accuracy)/n + z_score**2/(4*n**2))) / \
                       (1 + z_score**2/n)
            
            return {
                'accuracy_ci': {
                    'lower': max(0, ci_lower),
                    'upper': min(1, ci_upper),
                    'confidence_level': confidence_level
                }
            }
        except Exception as e:
            self.logger.error(f"Error calculating confidence intervals: {e}")
            raise
    
    def validate_inputs(self, y_true: np.ndarray, y_pred: np.ndarray,
                       y_proba: Optional[np.ndarray] = None) -> bool:
        """
        Validate input arrays for metric calculation.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels  
            y_proba: Optional prediction probabilities
            
        Returns:
            True if inputs are valid
        """
        try:
            # Check if arrays are not None
            if y_true is None or y_pred is None:
                raise ValueError("y_true and y_pred cannot be None")
            
            # Convert to numpy arrays
            y_true = np.asarray(y_true)
            y_pred = np.asarray(y_pred)
            
            # Check shapes match
            if y_true.shape[0] != y_pred.shape[0]:
                raise ValueError("y_true and y_pred must have same length")
            
            # Check for empty arrays
            if len(y_true) == 0:
                raise ValueError("Input arrays cannot be empty")
            
            # Validate probabilities if provided
            if y_proba is not None:
                y_proba = np.asarray(y_proba)
                
                if y_proba.shape[0] != y_true.shape[0]:
                    raise ValueError("y_proba must have same length as y_true")
                
                # Check probability values are in valid range
                if np.any(y_proba < 0) or np.any(y_proba > 1):
                    self.logger.warning("Probability values outside [0, 1] range detected")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Input validation failed: {e}")
            return False