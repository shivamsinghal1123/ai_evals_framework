"""
Classification Evaluator - Comprehensive classification model evaluation
=======================================================================
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple
from pathlib import Path
import logging
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score, log_loss, brier_score_loss,
    cohen_kappa_score, matthews_corrcoef, confusion_matrix,
    classification_report, precision_recall_curve, roc_curve,
    balanced_accuracy_score
)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

from core.base_evaluator import BaseEvaluator
from core.data_loader import DataLoader
from metrics.classification_metrics import ClassificationMetrics


class ClassificationEvaluator(BaseEvaluator):
    """
    Comprehensive evaluator for classification models.
    
    Calculates a wide range of classification metrics including:
    - Basic metrics (accuracy, precision, recall, F1, etc.)
    - Probabilistic metrics (ROC-AUC, PR-AUC, log loss, etc.)
    - Multi-class metrics (macro/micro/weighted averages)
    - Statistical metrics (confidence intervals, standard errors)
    - Threshold analysis and optimization
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        """
        Initialize classification evaluator.
        
        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        super().__init__(config, logger)
        self.data_loader = DataLoader(config)
        self.metrics_calculator = ClassificationMetrics()
        
        # Column mappings from config
        self.true_col = config.get('true_column', 'y_true')
        self.pred_col = config.get('pred_column', 'y_pred') 
        self.prob_cols = config.get('probability_columns', None)
        
        # Evaluation settings
        self.average_methods = config.get('average_methods', ['macro', 'micro', 'weighted'])
        self.beta_values = config.get('beta_values', [0.5, 2.0])
        self.confidence_level = config.get('confidence_level', 0.95)
        
    def load_data(self, filepath: Union[str, Path]) -> pd.DataFrame:
        """
        Load classification evaluation data.
        
        Args:
            filepath: Path to data file
            
        Returns:
            Loaded DataFrame
        """
        self.data = self.data_loader.load_data(filepath)
        self.logger.info(f"Loaded classification data: {self.data.shape}")
        return self.data
    
    def validate_data(self) -> bool:
        """
        Validate classification data format and content.
        
        Returns:
            True if data is valid
        """
        if self.data is None:
            self.logger.error("No data loaded")
            return False
        
        is_valid = self.data_loader.validate_classification_data(
            self.data, self.true_col, self.pred_col, self.prob_cols
        )
        
        if is_valid:
            self.is_validated = True
            self._extract_labels_and_predictions()
        
        return is_valid
    
    def _extract_labels_and_predictions(self) -> None:
        """Extract labels and predictions from data."""
        self.y_true = self.data[self.true_col].values
        self.y_pred = self.data[self.pred_col].values
        
        # Extract probabilities if available
        if self.prob_cols and all(col in self.data.columns for col in self.prob_cols):
            self.y_proba = self.data[self.prob_cols].values
        elif len([col for col in self.data.columns if 'prob' in col.lower()]) > 0:
            # Auto-detect probability columns
            prob_cols = [col for col in self.data.columns if 'prob' in col.lower()]
            self.y_proba = self.data[prob_cols].values
            self.logger.info(f"Auto-detected probability columns: {prob_cols}")
        else:
            self.y_proba = None
        
        # Get unique classes
        self.classes = np.unique(np.concatenate([self.y_true, self.y_pred]))
        self.n_classes = len(self.classes)
        
        # Determine if binary or multi-class
        self.is_binary = self.n_classes == 2
        
        self.logger.info(f"Classification setup: {self.n_classes} classes, binary: {self.is_binary}")
    
    def compute_metrics(self) -> Dict[str, Any]:
        """
        Compute comprehensive classification metrics.
        
        Returns:
            Dictionary containing all computed metrics
        """
        if not self.is_validated:
            raise ValueError("Data must be validated before computing metrics")
        
        self.results = {}
        
        # Basic metrics
        self.results['basic_metrics'] = self._compute_basic_metrics()
        
        # Probabilistic metrics (if probabilities available)
        if self.y_proba is not None:
            self.results['probabilistic_metrics'] = self._compute_probabilistic_metrics()
        
        # Multi-class specific metrics
        if not self.is_binary:
            self.results['multiclass_metrics'] = self._compute_multiclass_metrics()
        
        # Class-wise metrics
        self.results['classwise_metrics'] = self._compute_classwise_metrics()
        
        # Statistical metrics
        self.results['statistical_metrics'] = self._compute_statistical_metrics()
        
        # Confusion matrix
        self.results['confusion_matrix'] = self._compute_confusion_matrix()
        
        # Imbalanced data metrics
        self.results['imbalanced_metrics'] = self._compute_imbalanced_metrics()
        
        # Threshold analysis (for binary classification with probabilities)
        if self.is_binary and self.y_proba is not None:
            self.results['threshold_analysis'] = self._compute_threshold_analysis()
        
        self.logger.info("Classification metrics computation completed")
        return self.results
    
    def _compute_basic_metrics(self) -> Dict[str, float]:
        """Compute basic classification metrics."""
        metrics = {}
        
        # Accuracy
        metrics['accuracy'] = accuracy_score(self.y_true, self.y_pred)
        
        # Precision, Recall, F1 for different averaging methods
        for avg in self.average_methods:
            metrics[f'precision_{avg}'] = precision_score(
                self.y_true, self.y_pred, average=avg, zero_division=0
            )
            metrics[f'recall_{avg}'] = recall_score(
                self.y_true, self.y_pred, average=avg, zero_division=0
            )
            metrics[f'f1_{avg}'] = f1_score(
                self.y_true, self.y_pred, average=avg, zero_division=0
            )
            
            # F-beta scores
            for beta in self.beta_values:
                metrics[f'fbeta_{beta}_{avg}'] = fbeta_score(
                    self.y_true, self.y_pred, beta=beta, average=avg, zero_division=0
                )
        
        return metrics
    
    def _compute_probabilistic_metrics(self) -> Dict[str, float]:
        """Compute probabilistic classification metrics."""
        metrics = {}
        
        try:
            if self.is_binary:
                # For binary classification, use positive class probabilities
                y_prob_pos = self.y_proba[:, 1] if self.y_proba.shape[1] > 1 else self.y_proba[:, 0]
                
                # ROC-AUC
                metrics['roc_auc'] = roc_auc_score(self.y_true, y_prob_pos)
                
                # PR-AUC
                metrics['pr_auc'] = average_precision_score(self.y_true, y_prob_pos)
                
                # Log Loss
                metrics['log_loss'] = log_loss(self.y_true, self.y_proba)
                
                # Brier Score
                metrics['brier_score'] = brier_score_loss(self.y_true, y_prob_pos)
                
            else:
                # Multi-class metrics
                # One-vs-Rest ROC-AUC
                try:
                    metrics['roc_auc_ovr'] = roc_auc_score(
                        self.y_true, self.y_proba, multi_class='ovr', average='macro'
                    )
                except ValueError as e:
                    self.logger.warning(f"Could not compute ROC-AUC OVR: {e}")
                
                # One-vs-One ROC-AUC
                try:
                    metrics['roc_auc_ovo'] = roc_auc_score(
                        self.y_true, self.y_proba, multi_class='ovo', average='macro'
                    )
                except ValueError as e:
                    self.logger.warning(f"Could not compute ROC-AUC OVO: {e}")
                
                # Log Loss
                metrics['log_loss'] = log_loss(self.y_true, self.y_proba)
        
        except Exception as e:
            self.logger.warning(f"Error computing probabilistic metrics: {e}")
        
        return metrics
    
    def _compute_multiclass_metrics(self) -> Dict[str, float]:
        """Compute multi-class specific metrics."""
        metrics = {}
        
        # Cohen's Kappa
        metrics['cohen_kappa'] = cohen_kappa_score(self.y_true, self.y_pred)
        
        # Matthews Correlation Coefficient
        metrics['matthews_corrcoef'] = matthews_corrcoef(self.y_true, self.y_pred)
        
        return metrics
    
    def _compute_classwise_metrics(self) -> Dict[str, Dict[str, float]]:
        """Compute per-class metrics."""
        # Get classification report as dict
        report = classification_report(
            self.y_true, self.y_pred, output_dict=True, zero_division=0
        )
        
        # Extract per-class metrics
        classwise = {}
        for class_label in self.classes:
            if str(class_label) in report:
                classwise[str(class_label)] = report[str(class_label)]
        
        return classwise
    
    def _compute_statistical_metrics(self) -> Dict[str, Any]:
        """Compute statistical metrics and confidence intervals."""
        metrics = {}
        
        n_samples = len(self.y_true)
        
        # Accuracy confidence interval (Wilson score interval)
        accuracy = accuracy_score(self.y_true, self.y_pred)
        z_score = 1.96 if self.confidence_level == 0.95 else 2.576  # 99% CI
        
        ci_lower = (accuracy + z_score**2/(2*n_samples) - z_score * 
                   np.sqrt(accuracy*(1-accuracy)/n_samples + z_score**2/(4*n_samples**2))) / \
                   (1 + z_score**2/n_samples)
        ci_upper = (accuracy + z_score**2/(2*n_samples) + z_score * 
                   np.sqrt(accuracy*(1-accuracy)/n_samples + z_score**2/(4*n_samples**2))) / \
                   (1 + z_score**2/n_samples)
        
        metrics['accuracy_ci'] = {
            'lower': max(0, ci_lower),
            'upper': min(1, ci_upper),
            'confidence_level': self.confidence_level
        }
        
        # Standard error of accuracy
        metrics['accuracy_se'] = np.sqrt(accuracy * (1 - accuracy) / n_samples)
        
        return metrics
    
    def _compute_confusion_matrix(self) -> Dict[str, Any]:
        """Compute and format confusion matrix."""
        cm = confusion_matrix(self.y_true, self.y_pred, labels=self.classes)
        
        return {
            'matrix': cm.tolist(),
            'classes': self.classes.tolist(),
            'normalized': (cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]).tolist()
        }
    
    def _compute_imbalanced_metrics(self) -> Dict[str, float]:
        """Compute metrics for imbalanced datasets."""
        metrics = {}
        
        # Balanced accuracy
        metrics['balanced_accuracy'] = balanced_accuracy_score(self.y_true, self.y_pred)
        
        # G-mean (geometric mean of sensitivity and specificity for binary)
        if self.is_binary:
            tn, fp, fn, tp = confusion_matrix(self.y_true, self.y_pred).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics['g_mean'] = np.sqrt(sensitivity * specificity)
        
        # Class distribution analysis
        unique, counts = np.unique(self.y_true, return_counts=True)
        class_distribution = dict(zip(unique, counts))
        metrics['class_distribution'] = class_distribution
        
        # Imbalance ratio
        if len(counts) > 1:
            metrics['imbalance_ratio'] = max(counts) / min(counts)
        
        return metrics
    
    def _compute_threshold_analysis(self) -> Dict[str, Any]:
        """Compute threshold analysis for binary classification."""
        if not self.is_binary or self.y_proba is None:
            return {}
        
        y_prob_pos = self.y_proba[:, 1] if self.y_proba.shape[1] > 1 else self.y_proba[:, 0]
        
        # Precision-Recall curve
        precision, recall, pr_thresholds = precision_recall_curve(self.y_true, y_prob_pos)
        
        # ROC curve
        fpr, tpr, roc_thresholds = roc_curve(self.y_true, y_prob_pos)
        
        # Optimal threshold based on F1 score
        f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1])
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = pr_thresholds[optimal_idx]
        
        # Youden's J statistic for ROC
        j_scores = tpr - fpr
        youden_idx = np.argmax(j_scores)
        youden_threshold = roc_thresholds[youden_idx]
        
        return {
            'optimal_f1_threshold': optimal_threshold,
            'optimal_f1_score': f1_scores[optimal_idx],
            'youden_threshold': youden_threshold,
            'youden_j_statistic': j_scores[youden_idx],
            'pr_curve': {
                'precision': precision.tolist(),
                'recall': recall.tolist(),
                'thresholds': pr_thresholds.tolist()
            },
            'roc_curve': {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': roc_thresholds.tolist()
            }
        }
    
    def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive classification report.
        
        Returns:
            Dictionary containing the full evaluation report
        """
        if not self.results:
            self.compute_metrics()
        
        report = {
            'evaluation_type': 'classification',
            'dataset_info': {
                'n_samples': len(self.y_true),
                'n_classes': self.n_classes,
                'classes': self.classes.tolist(),
                'is_binary': self.is_binary,
                'has_probabilities': self.y_proba is not None
            },
            'metrics': self.results,
            'summary': self.get_summary()
        }
        
        return report
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of key classification metrics."""
        if not self.results:
            return {}
        
        summary = {
            'accuracy': self.results['basic_metrics']['accuracy'],
            'f1_macro': self.results['basic_metrics']['f1_macro'],
            'precision_macro': self.results['basic_metrics']['precision_macro'],
            'recall_macro': self.results['basic_metrics']['recall_macro']
        }
        
        # Add probabilistic metrics if available
        if 'probabilistic_metrics' in self.results:
            if 'roc_auc' in self.results['probabilistic_metrics']:
                summary['roc_auc'] = self.results['probabilistic_metrics']['roc_auc']
            elif 'roc_auc_ovr' in self.results['probabilistic_metrics']:
                summary['roc_auc_ovr'] = self.results['probabilistic_metrics']['roc_auc_ovr']
        
        # Add imbalanced metrics
        if 'imbalanced_metrics' in self.results:
            summary['balanced_accuracy'] = self.results['imbalanced_metrics']['balanced_accuracy']
        
        return summary
    
    def plot_confusion_matrix(self, figsize: Tuple[int, int] = (8, 6), 
                            save_path: Optional[str] = None) -> None:
        """
        Plot confusion matrix heatmap.
        
        Args:
            figsize: Figure size tuple
            save_path: Optional path to save the plot
        """
        if 'confusion_matrix' not in self.results:
            self.logger.warning("Confusion matrix not computed")
            return
        
        cm = np.array(self.results['confusion_matrix']['matrix'])
        classes = self.results['confusion_matrix']['classes']
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=classes, yticklabels=classes)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, figsize: Tuple[int, int] = (8, 6),
                      save_path: Optional[str] = None) -> None:
        """
        Plot ROC curve for binary classification.
        
        Args:
            figsize: Figure size tuple
            save_path: Optional path to save the plot
        """
        if not self.is_binary or 'threshold_analysis' not in self.results:
            self.logger.warning("ROC curve only available for binary classification with probabilities")
            return
        
        roc_data = self.results['threshold_analysis']['roc_curve']
        auc_score = self.results['probabilistic_metrics']['roc_auc']
        
        plt.figure(figsize=figsize)
        plt.plot(roc_data['fpr'], roc_data['tpr'], 
                label=f'ROC Curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()