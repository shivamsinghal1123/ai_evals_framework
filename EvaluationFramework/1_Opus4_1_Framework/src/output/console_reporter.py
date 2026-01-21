"""
Console Reporter - Format and display results in console
========================================================
"""

from typing import Dict, Any, List, Optional
import json
from datetime import datetime
import logging


class ConsoleReporter:
    """
    Formats and displays evaluation results in the console.
    
    Provides various output formats and styling options for
    presenting evaluation metrics and results.
    """
    
    def __init__(self, width: int = 80):
        """
        Initialize console reporter.
        
        Args:
            width: Console width for formatting
        """
        self.width = width
        self.logger = logging.getLogger(__name__)
    
    def print_header(self, title: str, subtitle: Optional[str] = None) -> None:
        """
        Print formatted header.
        
        Args:
            title: Main title
            subtitle: Optional subtitle
        """
        print("=" * self.width)
        print(f" {title.center(self.width - 2)} ")
        if subtitle:
            print(f" {subtitle.center(self.width - 2)} ")
        print("=" * self.width)
        print()
    
    def print_section(self, section_name: str) -> None:
        """
        Print section header.
        
        Args:
            section_name: Name of the section
        """
        print(f"\n{section_name.upper()}")
        print("-" * len(section_name))
    
    def print_metrics(self, metrics: Dict[str, Any], 
                     title: Optional[str] = None,
                     precision: int = 4) -> None:
        """
        Print metrics in formatted table.
        
        Args:
            metrics: Dictionary of metrics
            title: Optional section title
            precision: Decimal precision for float values
        """
        if title:
            self.print_section(title)
        
        if not metrics:
            print("No metrics to display.")
            return
        
        # Calculate column widths
        max_name_width = max(len(str(k)) for k in metrics.keys())
        max_value_width = max(len(self._format_value(v, precision)) for v in metrics.values())
        
        # Ensure minimum widths
        name_width = max(max_name_width, 20)
        value_width = max(max_value_width, 10)
        
        # Print table header
        print(f"{'Metric':<{name_width}} | {'Value':>{value_width}}")
        print("-" * (name_width + value_width + 3))
        
        # Print metrics
        for key, value in metrics.items():
            formatted_value = self._format_value(value, precision)
            print(f"{key:<{name_width}} | {formatted_value:>{value_width}}")
        
        print()
    
    def print_confusion_matrix(self, confusion_matrix: Dict[str, Any]) -> None:
        """
        Print confusion matrix.
        
        Args:
            confusion_matrix: Dictionary containing matrix and labels
        """
        self.print_section("Confusion Matrix")
        
        matrix = confusion_matrix.get('matrix', [])
        labels = confusion_matrix.get('classes', [])
        
        if not matrix or not labels:
            print("No confusion matrix data available.")
            return
        
        # Calculate column widths
        max_label_width = max(len(str(label)) for label in labels)
        max_value_width = max(len(str(val)) for row in matrix for val in row)
        cell_width = max(max_label_width, max_value_width, 4)
        
        # Print header
        print(f"{'':>{cell_width}} ", end="")
        for label in labels:
            print(f"{str(label):>{cell_width}} ", end="")
        print("(Predicted)")
        
        # Print matrix rows
        for i, (true_label, row) in enumerate(zip(labels, matrix)):
            print(f"{str(true_label):>{cell_width}} ", end="")
            for value in row:
                print(f"{value:>{cell_width}} ", end="")
            if i == len(labels) // 2:
                print("(True)")
            else:
                print()
        
        print()
    
    def print_class_report(self, class_metrics: Dict[str, Dict[str, float]]) -> None:
        """
        Print per-class metrics report.
        
        Args:
            class_metrics: Dictionary of per-class metrics
        """
        self.print_section("Per-Class Metrics")
        
        if not class_metrics:
            print("No per-class metrics available.")
            return
        
        # Get all metric names
        all_metrics = set()
        for class_data in class_metrics.values():
            if isinstance(class_data, dict):
                all_metrics.update(class_data.keys())
        
        if not all_metrics:
            print("No metrics found in class data.")
            return
        
        # Calculate column widths
        class_width = max(len(str(class_name)) for class_name in class_metrics.keys())
        class_width = max(class_width, 8)
        
        metric_width = 10
        
        # Print header
        header = f"{'Class':<{class_width}}"
        for metric in sorted(all_metrics):
            header += f" | {metric:>{metric_width}}"
        print(header)
        print("-" * len(header))
        
        # Print class metrics
        for class_name, metrics in class_metrics.items():
            if isinstance(metrics, dict):
                row = f"{str(class_name):<{class_width}}"
                for metric in sorted(all_metrics):
                    value = metrics.get(metric, 0.0)
                    formatted_value = self._format_value(value, 3)
                    row += f" | {formatted_value:>{metric_width}}"
                print(row)
        
        print()
    
    def print_summary(self, summary: Dict[str, Any]) -> None:
        """
        Print evaluation summary.
        
        Args:
            summary: Summary dictionary
        """
        self.print_section("Summary")
        
        if not summary:
            print("No summary available.")
            return
        
        for key, value in summary.items():
            formatted_value = self._format_value(value, 4)
            print(f"  {key}: {formatted_value}")
        
        print()
    
    def print_dataset_info(self, dataset_info: Dict[str, Any]) -> None:
        """
        Print dataset information.
        
        Args:
            dataset_info: Dataset information dictionary
        """
        self.print_section("Dataset Information")
        
        if not dataset_info:
            print("No dataset information available.")
            return
        
        for key, value in dataset_info.items():
            if isinstance(value, (list, tuple)):
                if len(value) <= 5:
                    formatted_value = str(value)
                else:
                    formatted_value = f"[{len(value)} items: {value[0]}, {value[1]}, ...]"
            else:
                formatted_value = self._format_value(value)
            
            print(f"  {key}: {formatted_value}")
        
        print()
    
    def print_full_report(self, results: Dict[str, Any], 
                         evaluation_type: str = "Evaluation") -> None:
        """
        Print complete evaluation report.
        
        Args:
            results: Full results dictionary
            evaluation_type: Type of evaluation for title
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Header
        self.print_header(
            f"{evaluation_type} Results",
            f"Generated on {timestamp}"
        )
        
        # Dataset info
        if 'dataset_info' in results:
            self.print_dataset_info(results['dataset_info'])
        
        # Basic metrics
        if 'basic_metrics' in results:
            self.print_metrics(results['basic_metrics'], 'Basic Metrics')
        
        # Probabilistic metrics
        if 'probabilistic_metrics' in results:
            self.print_metrics(results['probabilistic_metrics'], 'Probabilistic Metrics')
        
        # Multiclass metrics
        if 'multiclass_metrics' in results:
            self.print_metrics(results['multiclass_metrics'], 'Multi-class Metrics')
        
        # Text generation metrics
        if 'text_generation_metrics' in results:
            self.print_metrics(results['text_generation_metrics'], 'Text Generation Metrics')
        
        # Semantic metrics
        if 'semantic_metrics' in results:
            self.print_metrics(results['semantic_metrics'], 'Semantic Metrics')
        
        # Diversity metrics
        if 'diversity_metrics' in results:
            self.print_metrics(results['diversity_metrics'], 'Diversity Metrics')
        
        # Confusion matrix
        if 'confusion_matrix' in results:
            self.print_confusion_matrix(results['confusion_matrix'])
        
        # Per-class metrics
        if 'classwise_metrics' in results:
            self.print_class_report(results['classwise_metrics'])
        
        # Summary
        if 'summary' in results:
            self.print_summary(results['summary'])
        
        # Footer
        print("=" * self.width)
        print(f"Report generated by AI Evaluation Framework")
        print("=" * self.width)
    
    def print_comparison(self, results_list: List[Dict[str, Any]], 
                        labels: List[str]) -> None:
        """
        Print comparison between multiple evaluation results.
        
        Args:
            results_list: List of result dictionaries
            labels: Labels for each result set
        """
        if len(results_list) != len(labels):
            raise ValueError("Number of results must match number of labels")
        
        self.print_header("Evaluation Comparison")
        
        # Extract and compare basic metrics
        all_metrics = set()
        for results in results_list:
            if 'basic_metrics' in results:
                all_metrics.update(results['basic_metrics'].keys())
            if 'summary' in results:
                all_metrics.update(results['summary'].keys())
        
        if not all_metrics:
            print("No comparable metrics found.")
            return
        
        # Print comparison table
        metric_width = max(len(metric) for metric in all_metrics)
        metric_width = max(metric_width, 15)
        
        label_width = max(len(label) for label in labels)
        label_width = max(label_width, 10)
        
        # Header
        header = f"{'Metric':<{metric_width}}"
        for label in labels:
            header += f" | {label:>{label_width}}"
        print(header)
        print("-" * len(header))
        
        # Metrics rows
        for metric in sorted(all_metrics):
            row = f"{metric:<{metric_width}}"
            for results in results_list:
                value = None
                if 'basic_metrics' in results and metric in results['basic_metrics']:
                    value = results['basic_metrics'][metric]
                elif 'summary' in results and metric in results['summary']:
                    value = results['summary'][metric]
                
                formatted_value = self._format_value(value, 4) if value is not None else "N/A"
                row += f" | {formatted_value:>{label_width}}"
            print(row)
        
        print()
    
    def _format_value(self, value: Any, precision: int = 4) -> str:
        """
        Format value for display.
        
        Args:
            value: Value to format
            precision: Decimal precision for floats
            
        Returns:
            Formatted string
        """
        if value is None:
            return "N/A"
        elif isinstance(value, float):
            if abs(value) < 1e-10:
                return "0.0000"
            return f"{value:.{precision}f}"
        elif isinstance(value, (int, bool)):
            return str(value)
        elif isinstance(value, (list, tuple)):
            if len(value) <= 3:
                return str(value)
            else:
                return f"[{len(value)} items]"
        elif isinstance(value, dict):
            return f"{{...}} ({len(value)} keys)"
        else:
            return str(value)[:20]  # Truncate long strings