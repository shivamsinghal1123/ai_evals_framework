"""
Base Evaluator Class - Abstract base class for all evaluators
============================================================
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union
import pandas as pd
import logging
from pathlib import Path


class BaseEvaluator(ABC):
    """
    Abstract base class that all evaluators should inherit from.
    
    This class provides the core interface and common functionality
    for all evaluation types (classification, generative, etc.).
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        """
        Initialize the base evaluator.
        
        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.data: Optional[pd.DataFrame] = None
        self.results: Dict[str, Any] = {}
        self.is_validated = False
    
    @abstractmethod
    def load_data(self, filepath: Union[str, Path]) -> pd.DataFrame:
        """
        Load evaluation data from file.
        
        Args:
            filepath: Path to the data file
            
        Returns:
            Loaded data as DataFrame
        """
        pass
    
    @abstractmethod
    def validate_data(self) -> bool:
        """
        Validate the loaded data format and content.
        
        Returns:
            True if data is valid, False otherwise
        """
        pass
    
    @abstractmethod
    def compute_metrics(self) -> Dict[str, Any]:
        """
        Compute evaluation metrics.
        
        Returns:
            Dictionary containing computed metrics
        """
        pass
    
    @abstractmethod
    def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.
        
        Returns:
            Dictionary containing the full report
        """
        pass
    
    def export_results(self, output_path: Union[str, Path]) -> None:
        """
        Export evaluation results to file.
        
        Args:
            output_path: Path where results should be saved
        """
        if not self.results:
            raise ValueError("No results to export. Run compute_metrics first.")
        
        output_path = Path(output_path)
        
        if output_path.suffix == '.csv':
            self._export_csv(output_path)
        elif output_path.suffix == '.json':
            self._export_json(output_path)
        else:
            raise ValueError(f"Unsupported output format: {output_path.suffix}")
    
    def display_results(self) -> None:
        """Display evaluation results in console."""
        if not self.results:
            self.logger.warning("No results to display. Run compute_metrics first.")
            return
        
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        
        for section, data in self.results.items():
            print(f"\n{section.upper()}:")
            print("-" * len(section))
            
            if isinstance(data, dict):
                for key, value in data.items():
                    if isinstance(value, float):
                        print(f"  {key}: {value:.4f}")
                    else:
                        print(f"  {key}: {value}")
            else:
                print(f"  {data}")
    
    def _export_csv(self, output_path: Path) -> None:
        """Export results as CSV file."""
        import csv
        
        with open(output_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Metric', 'Value'])
            
            for section, data in self.results.items():
                if isinstance(data, dict):
                    for key, value in data.items():
                        writer.writerow([f"{section}_{key}", value])
                else:
                    writer.writerow([section, data])
    
    def _export_json(self, output_path: Path) -> None:
        """Export results as JSON file."""
        import json
        
        with open(output_path, 'w') as jsonfile:
            json.dump(self.results, jsonfile, indent=2, default=str)
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get a summary of key metrics.
        
        Returns:
            Dictionary containing summary metrics
        """
        if not self.results:
            return {}
        
        # This should be overridden by specific evaluators
        return {"status": "completed", "total_metrics": len(self.results)}
    
    def reset(self) -> None:
        """Reset evaluator state."""
        self.data = None
        self.results = {}
        self.is_validated = False
        self.logger.info("Evaluator state reset")