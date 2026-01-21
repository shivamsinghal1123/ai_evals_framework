"""
Main Application - AI Evaluation Framework Entry Point
=====================================================

This is the main entry point for the AI Evaluation Framework.
It provides a command-line interface and programmatic access
to the evaluation capabilities.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.config_manager import ConfigManager
from src.core.data_loader import DataLoader
from src.evaluators.classification_evaluator import ClassificationEvaluator
from src.evaluators.generative_evaluator import GenerativeEvaluator
from src.output.console_reporter import ConsoleReporter
from src.output.csv_exporter import CSVExporter
from src.utils.logger import get_logger


class EvaluationFramework:
    """
    Main framework class that orchestrates evaluation tasks.
    
    Provides high-level interface for running evaluations with
    different configurations and data sources.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize evaluation framework.
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        if config_path:
            self.config = ConfigManager(config_path)
        else:
            default_config = Path(__file__).parent / "configs" / "default_config.yaml"
            self.config = ConfigManager(default_config)
        
        # Setup logging
        self.logger = get_logger("EvaluationFramework")
        
        # Initialize components
        self.data_loader = DataLoader(self.config.to_dict())
        self.console_reporter = ConsoleReporter()
        self.csv_exporter = CSVExporter()
        
        self.logger.info("AI Evaluation Framework initialized")
    
    def run_classification_evaluation(self, data_path: str, 
                                    output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Run classification evaluation.
        
        Args:
            data_path: Path to evaluation data
            output_dir: Optional output directory for results
            
        Returns:
            Evaluation results dictionary
        """
        self.logger.info(f"Starting classification evaluation with data: {data_path}")
        
        # Load classification configuration
        config_path = Path(__file__).parent / "configs" / "classification_config.yaml"
        if config_path.exists():
            self.config.load_config(config_path)
        
        # Initialize evaluator
        evaluator = ClassificationEvaluator(self.config.to_dict(), self.logger)
        
        try:
            # Load and validate data
            evaluator.load_data(data_path)
            
            if not evaluator.validate_data():
                raise ValueError("Data validation failed")
            
            # Compute metrics
            results = evaluator.compute_metrics()
            
            # Generate report
            report = evaluator.generate_report()
            
            # Display results
            self.console_reporter.print_full_report(report, "Classification Evaluation")
            
            # Export results if output directory specified
            if output_dir:
                self._export_results(report, output_dir, "classification")
            
            self.logger.info("Classification evaluation completed successfully")
            return report
            
        except Exception as e:
            self.logger.error(f"Classification evaluation failed: {e}")
            raise
    
    def run_generative_evaluation(self, data_path: str,
                                output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Run generative AI evaluation.
        
        Args:
            data_path: Path to evaluation data
            output_dir: Optional output directory for results
            
        Returns:
            Evaluation results dictionary
        """
        self.logger.info(f"Starting generative evaluation with data: {data_path}")
        
        # Load generative configuration
        config_path = Path(__file__).parent / "configs" / "generative_config.yaml"
        if config_path.exists():
            self.config.load_config(config_path)
        
        # Initialize evaluator
        evaluator = GenerativeEvaluator(self.config.to_dict(), self.logger)
        
        try:
            # Load and validate data
            evaluator.load_data(data_path)
            
            if not evaluator.validate_data():
                raise ValueError("Data validation failed")
            
            # Compute metrics
            results = evaluator.compute_metrics()
            
            # Generate report
            report = evaluator.generate_report()
            
            # Display results
            self.console_reporter.print_full_report(report, "Generative AI Evaluation")
            
            # Export results if output directory specified
            if output_dir:
                self._export_results(report, output_dir, "generative")
            
            self.logger.info("Generative evaluation completed successfully")
            return report
            
        except Exception as e:
            self.logger.error(f"Generative evaluation failed: {e}")
            raise
    
    def compare_evaluations(self, results_list: List[Dict[str, Any]],
                          labels: List[str],
                          output_dir: Optional[str] = None) -> None:
        """
        Compare multiple evaluation results.
        
        Args:
            results_list: List of evaluation result dictionaries
            labels: Labels for each evaluation
            output_dir: Optional output directory
        """
        self.logger.info(f"Comparing {len(results_list)} evaluations")
        
        # Display comparison
        self.console_reporter.print_comparison(results_list, labels)
        
        # Export comparison if output directory specified
        if output_dir:
            output_path = Path(output_dir) / "evaluation_comparison.csv"
            self.csv_exporter.export_comparison(results_list, labels, output_path)
            
            self.logger.info(f"Comparison exported to {output_path}")
    
    def _export_results(self, results: Dict[str, Any], 
                       output_dir: str, evaluation_type: str) -> None:
        """
        Export evaluation results to files.
        
        Args:
            results: Evaluation results
            output_dir: Output directory
            evaluation_type: Type of evaluation
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Export detailed results as CSV
        csv_path = output_path / f"{evaluation_type}_detailed_results.csv"
        self.csv_exporter.export_detailed_results(results, csv_path)
        
        # Export metrics summary
        if 'metrics' in results:
            metrics_path = output_path / f"{evaluation_type}_metrics.csv"
            self.csv_exporter.export_metrics(results['metrics'], metrics_path)
        
        # Export confusion matrix if available (classification)
        if 'metrics' in results and 'confusion_matrix' in results['metrics']:
            cm_path = output_path / f"{evaluation_type}_confusion_matrix.csv"
            self.csv_exporter.export_confusion_matrix(
                results['metrics']['confusion_matrix'], cm_path
            )
        
        self.logger.info(f"Results exported to {output_dir}")


def create_arg_parser() -> argparse.ArgumentParser:
    """Create command line argument parser."""
    parser = argparse.ArgumentParser(
        description="AI Evaluation Framework - Comprehensive model evaluation tool"
    )
    
    parser.add_argument(
        "evaluation_type",
        choices=["classification", "generative"],
        help="Type of evaluation to run"
    )
    
    parser.add_argument(
        "data_path",
        help="Path to evaluation data file"
    )
    
    parser.add_argument(
        "-c", "--config",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "-o", "--output",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    parser.add_argument(
        "--no-console",
        action="store_true",
        help="Disable console output"
    )
    
    return parser


def main():
    """Main entry point for command line interface."""
    parser = create_arg_parser()
    args = parser.parse_args()
    
    try:
        # Initialize framework
        framework = EvaluationFramework(args.config)
        
        # Set log level
        if hasattr(args, 'log_level'):
            import logging
            logging.getLogger().setLevel(getattr(logging, args.log_level))
        
        # Run evaluation
        if args.evaluation_type == "classification":
            results = framework.run_classification_evaluation(
                args.data_path, args.output
            )
        elif args.evaluation_type == "generative":
            results = framework.run_generative_evaluation(
                args.data_path, args.output
            )
        
        print("\n✅ Evaluation completed successfully!")
        
        if args.output:
            print(f"📁 Results saved to: {args.output}")
        
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"❌ Validation error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()