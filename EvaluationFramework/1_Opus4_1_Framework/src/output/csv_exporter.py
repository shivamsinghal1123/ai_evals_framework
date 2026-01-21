"""
CSV Exporter - Export evaluation results to CSV format
======================================================
"""

import csv
import json
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import pandas as pd
from datetime import datetime
import logging


class CSVExporter:
    """
    Exports evaluation results to CSV format.
    
    Provides various CSV export options for metrics, detailed results,
    and comparative analysis.
    """
    
    def __init__(self):
        """Initialize CSV exporter."""
        self.logger = logging.getLogger(__name__)
    
    def export_metrics(self, metrics: Dict[str, Any], 
                      output_path: Union[str, Path],
                      include_metadata: bool = True) -> None:
        """
        Export metrics to CSV file.
        
        Args:
            metrics: Dictionary of metrics to export
            output_path: Path for output CSV file
            include_metadata: Whether to include metadata
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Flatten nested metrics
        flattened_metrics = self._flatten_dict(metrics)
        
        try:
            with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                
                # Write header
                if include_metadata:
                    writer.writerow(['# AI Evaluation Framework Results'])
                    writer.writerow([f'# Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'])
                    writer.writerow(['# Metric', 'Value'])
                    writer.writerow([])  # Empty row
                
                writer.writerow(['Metric', 'Value'])
                
                # Write metrics
                for metric_name, value in flattened_metrics.items():
                    formatted_value = self._format_csv_value(value)
                    writer.writerow([metric_name, formatted_value])
            
            self.logger.info(f"Metrics exported to {output_path}")
            
        except Exception as e:
            self.logger.error(f"Error exporting metrics to CSV: {e}")
            raise
    
    def export_detailed_results(self, results: Dict[str, Any],
                              output_path: Union[str, Path]) -> None:
        """
        Export detailed evaluation results to CSV.
        
        Args:
            results: Complete results dictionary
            output_path: Path for output CSV file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                
                # Write header with metadata
                writer.writerow(['AI Evaluation Framework - Detailed Results'])
                writer.writerow([f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'])
                writer.writerow(['Evaluation Type:', results.get('evaluation_type', 'Unknown')])
                writer.writerow([])  # Empty row
                
                # Dataset information
                if 'dataset_info' in results:
                    writer.writerow(['=== Dataset Information ==='])
                    dataset_info = results['dataset_info']
                    for key, value in dataset_info.items():
                        writer.writerow([key, self._format_csv_value(value)])
                    writer.writerow([])  # Empty row
                
                # Export each metrics section
                sections = [
                    ('basic_metrics', 'Basic Metrics'),
                    ('probabilistic_metrics', 'Probabilistic Metrics'),
                    ('multiclass_metrics', 'Multi-class Metrics'),
                    ('text_generation_metrics', 'Text Generation Metrics'),
                    ('semantic_metrics', 'Semantic Metrics'),
                    ('diversity_metrics', 'Diversity Metrics'),
                    ('fluency_metrics', 'Fluency Metrics'),
                    ('efficiency_metrics', 'Efficiency Metrics'),
                    ('imbalanced_metrics', 'Imbalanced Dataset Metrics')
                ]
                
                for section_key, section_name in sections:
                    if section_key in results:
                        writer.writerow([f'=== {section_name} ==='])
                        
                        section_data = results[section_key]
                        if isinstance(section_data, dict):
                            flattened = self._flatten_dict(section_data)
                            for metric, value in flattened.items():
                                writer.writerow([metric, self._format_csv_value(value)])
                        else:
                            writer.writerow([section_name, self._format_csv_value(section_data)])
                        
                        writer.writerow([])  # Empty row
                
                # Confusion matrix
                if 'confusion_matrix' in results:
                    writer.writerow(['=== Confusion Matrix ==='])
                    cm_data = results['confusion_matrix']
                    
                    if 'matrix' in cm_data and 'classes' in cm_data:
                        matrix = cm_data['matrix']
                        classes = cm_data['classes']
                        
                        # Header row
                        header = ['True/Predicted'] + [str(cls) for cls in classes]
                        writer.writerow(header)
                        
                        # Matrix rows
                        for i, (true_class, row) in enumerate(zip(classes, matrix)):
                            csv_row = [str(true_class)] + [str(val) for val in row]
                            writer.writerow(csv_row)
                    
                    writer.writerow([])  # Empty row
                
                # Summary
                if 'summary' in results:
                    writer.writerow(['=== Summary ==='])
                    summary = results['summary']
                    for key, value in summary.items():
                        writer.writerow([key, self._format_csv_value(value)])
            
            self.logger.info(f"Detailed results exported to {output_path}")
            
        except Exception as e:
            self.logger.error(f"Error exporting detailed results: {e}")
            raise
    
    def export_comparison(self, results_list: List[Dict[str, Any]],
                         labels: List[str],
                         output_path: Union[str, Path]) -> None:
        """
        Export comparison between multiple evaluation results.
        
        Args:
            results_list: List of result dictionaries
            labels: Labels for each result set
            output_path: Path for output CSV file
        """
        if len(results_list) != len(labels):
            raise ValueError("Number of results must match number of labels")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Collect all metrics across all results
            all_metrics = set()
            
            for results in results_list:
                for section_name in ['basic_metrics', 'probabilistic_metrics', 'summary']:
                    if section_name in results and isinstance(results[section_name], dict):
                        flattened = self._flatten_dict(results[section_name])
                        all_metrics.update(flattened.keys())
            
            with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                
                # Header
                writer.writerow(['AI Evaluation Framework - Comparison Results'])
                writer.writerow([f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'])
                writer.writerow(['Comparing:', ', '.join(labels)])
                writer.writerow([])  # Empty row
                
                # Comparison table
                header = ['Metric'] + labels
                writer.writerow(header)
                
                for metric in sorted(all_metrics):
                    row = [metric]
                    
                    for results in results_list:
                        value = None
                        
                        # Search for metric in different sections
                        for section_name in ['basic_metrics', 'probabilistic_metrics', 'summary']:
                            if section_name in results and isinstance(results[section_name], dict):
                                flattened = self._flatten_dict(results[section_name])
                                if metric in flattened:
                                    value = flattened[metric]
                                    break
                        
                        formatted_value = self._format_csv_value(value) if value is not None else 'N/A'
                        row.append(formatted_value)
                    
                    writer.writerow(row)
            
            self.logger.info(f"Comparison results exported to {output_path}")
            
        except Exception as e:
            self.logger.error(f"Error exporting comparison: {e}")
            raise
    
    def export_confusion_matrix(self, confusion_matrix: Dict[str, Any],
                              output_path: Union[str, Path]) -> None:
        """
        Export confusion matrix to CSV.
        
        Args:
            confusion_matrix: Confusion matrix data
            output_path: Path for output CSV file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            matrix = confusion_matrix.get('matrix', [])
            classes = confusion_matrix.get('classes', [])
            
            if not matrix or not classes:
                raise ValueError("Invalid confusion matrix data")
            
            with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                
                # Header
                writer.writerow(['Confusion Matrix'])
                writer.writerow([f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'])
                writer.writerow([])  # Empty row
                
                # Matrix with labels
                header = ['True\\Predicted'] + [str(cls) for cls in classes]
                writer.writerow(header)
                
                for i, (true_class, row) in enumerate(zip(classes, matrix)):
                    csv_row = [str(true_class)] + [str(val) for val in row]
                    writer.writerow(csv_row)
            
            self.logger.info(f"Confusion matrix exported to {output_path}")
            
        except Exception as e:
            self.logger.error(f"Error exporting confusion matrix: {e}")
            raise
    
    def export_to_dataframe(self, metrics: Dict[str, Any]) -> pd.DataFrame:
        """
        Convert metrics to pandas DataFrame.
        
        Args:
            metrics: Dictionary of metrics
            
        Returns:
            DataFrame with metrics
        """
        flattened_metrics = self._flatten_dict(metrics)
        
        df_data = {
            'Metric': list(flattened_metrics.keys()),
            'Value': [self._format_csv_value(v) for v in flattened_metrics.values()]
        }
        
        return pd.DataFrame(df_data)
    
    def _flatten_dict(self, d: Dict[str, Any], parent_key: str = '', sep: str = '_') -> Dict[str, Any]:
        """
        Flatten nested dictionary.
        
        Args:
            d: Dictionary to flatten
            parent_key: Parent key prefix
            sep: Separator for nested keys
            
        Returns:
            Flattened dictionary
        """
        items = []
        
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        
        return dict(items)
    
    def _format_csv_value(self, value: Any) -> str:
        """
        Format value for CSV output.
        
        Args:
            value: Value to format
            
        Returns:
            Formatted string
        """
        if value is None:
            return 'N/A'
        elif isinstance(value, float):
            return f"{value:.6f}"
        elif isinstance(value, (list, tuple)):
            if len(value) <= 5:
                return str(value)
            else:
                return f"[{len(value)} items: {value[0]}, {value[1]}, ...]"
        elif isinstance(value, dict):
            return json.dumps(value, default=str)
        else:
            return str(value)