"""
Visualization - Plotting and visualization utilities
===================================================
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import logging


class Visualization:
    """
    Visualization utilities for evaluation results.
    
    Provides methods for creating plots and charts for various
    evaluation metrics and results visualization.
    """
    
    def __init__(self, style: str = 'seaborn-v0_8', figsize: Tuple[int, int] = (10, 6)):
        """
        Initialize visualization helper.
        
        Args:
            style: Matplotlib style to use
            figsize: Default figure size
        """
        self.logger = logging.getLogger(__name__)
        self.default_figsize = figsize
        
        # Set style
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use('default')
            self.logger.warning(f"Style '{style}' not available, using default")
        
        # Set color palette
        sns.set_palette("husl")
    
    def plot_confusion_matrix(self, confusion_matrix: np.ndarray, 
                            class_labels: List[str],
                            title: str = "Confusion Matrix",
                            normalize: bool = False,
                            figsize: Optional[Tuple[int, int]] = None,
                            save_path: Optional[str] = None) -> None:
        """
        Plot confusion matrix heatmap.
        
        Args:
            confusion_matrix: 2D array of confusion matrix
            class_labels: List of class labels
            title: Plot title
            normalize: Whether to normalize values
            figsize: Figure size
            save_path: Path to save the plot
        """
        figsize = figsize or self.default_figsize
        
        if normalize:
            cm = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
        else:
            cm = confusion_matrix
            fmt = 'd'
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=class_labels, yticklabels=class_labels)
        plt.title(title)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, fpr: np.ndarray, tpr: np.ndarray, 
                      auc_score: float,
                      title: str = "ROC Curve",
                      figsize: Optional[Tuple[int, int]] = None,
                      save_path: Optional[str] = None) -> None:
        """
        Plot ROC curve.
        
        Args:
            fpr: False positive rates
            tpr: True positive rates
            auc_score: AUC score
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
        """
        figsize = figsize or self.default_figsize
        
        plt.figure(figsize=figsize)
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.8, label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_precision_recall_curve(self, precision: np.ndarray, recall: np.ndarray,
                                  ap_score: float,
                                  title: str = "Precision-Recall Curve",
                                  figsize: Optional[Tuple[int, int]] = None,
                                  save_path: Optional[str] = None) -> None:
        """
        Plot precision-recall curve.
        
        Args:
            precision: Precision values
            recall: Recall values
            ap_score: Average precision score
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
        """
        figsize = figsize or self.default_figsize
        
        plt.figure(figsize=figsize)
        plt.plot(recall, precision, label=f'PR Curve (AP = {ap_score:.3f})', linewidth=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_metrics_comparison(self, metrics_dict: Dict[str, float],
                              title: str = "Metrics Comparison",
                              figsize: Optional[Tuple[int, int]] = None,
                              save_path: Optional[str] = None) -> None:
        """
        Plot bar chart comparing different metrics.
        
        Args:
            metrics_dict: Dictionary of metric names and values
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
        """
        figsize = figsize or self.default_figsize
        
        metrics_names = list(metrics_dict.keys())
        metrics_values = list(metrics_dict.values())
        
        plt.figure(figsize=figsize)
        bars = plt.bar(metrics_names, metrics_values)
        plt.title(title)
        plt.xlabel('Metrics')
        plt.ylabel('Score')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_class_distribution(self, class_counts: Dict[str, int],
                              title: str = "Class Distribution",
                              figsize: Optional[Tuple[int, int]] = None,
                              save_path: Optional[str] = None) -> None:
        """
        Plot class distribution as pie chart.
        
        Args:
            class_counts: Dictionary of class names and counts
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
        """
        figsize = figsize or self.default_figsize
        
        labels = list(class_counts.keys())
        sizes = list(class_counts.values())
        
        plt.figure(figsize=figsize)
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
        plt.title(title)
        plt.axis('equal')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_metric_trends(self, metric_history: Dict[str, List[float]],
                          title: str = "Metric Trends",
                          figsize: Optional[Tuple[int, int]] = None,
                          save_path: Optional[str] = None) -> None:
        """
        Plot metric trends over time/iterations.
        
        Args:
            metric_history: Dictionary mapping metric names to lists of values
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
        """
        figsize = figsize or self.default_figsize
        
        plt.figure(figsize=figsize)
        
        for metric_name, values in metric_history.items():
            plt.plot(values, label=metric_name, marker='o')
        
        plt.title(title)
        plt.xlabel('Iteration/Time')
        plt.ylabel('Metric Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_all_plots(self, results: Dict[str, Any], 
                      output_dir: str,
                      prefix: str = "eval") -> None:
        """
        Save all relevant plots for evaluation results.
        
        Args:
            results: Evaluation results dictionary
            output_dir: Directory to save plots
            prefix: Prefix for plot filenames
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Plot confusion matrix if available
        if 'confusion_matrix' in results:
            cm_data = results['confusion_matrix']
            self.plot_confusion_matrix(
                np.array(cm_data['matrix']),
                cm_data['classes'],
                save_path=str(output_path / f"{prefix}_confusion_matrix.png")
            )
        
        # Plot ROC curve if available
        if 'threshold_analysis' in results and 'roc_curve' in results['threshold_analysis']:
            roc_data = results['threshold_analysis']['roc_curve']
            auc_score = results.get('probabilistic_metrics', {}).get('roc_auc', 0)
            self.plot_roc_curve(
                np.array(roc_data['fpr']),
                np.array(roc_data['tpr']),
                auc_score,
                save_path=str(output_path / f"{prefix}_roc_curve.png")
            )
        
        # Plot metrics comparison
        if 'basic_metrics' in results:
            self.plot_metrics_comparison(
                results['basic_metrics'],
                title="Basic Metrics Comparison",
                save_path=str(output_path / f"{prefix}_metrics_comparison.png")
            )
        
        self.logger.info(f"Plots saved to {output_dir}")