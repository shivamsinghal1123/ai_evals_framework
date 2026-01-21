#!/usr/bin/env python3
"""
Example - Complete Classification AI Evaluation Workflow
========================================================

This script demonstrates a complete end-to-end workflow for evaluating 
classification AI models using the AI Evaluation Framework. It covers 
classification tasks with configurable output options.

Usage:
    python tests/example_complete_classification_workflow.py
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# Add parent directory to path so we can import src modules
sys.path.append(str(Path(__file__).parent.parent))

try:
    from src.core.config_manager import ConfigManager
    from src.evaluators.classification_evaluator import ClassificationEvaluator
    from src.output.console_reporter import ConsoleReporter
    from src.output.csv_exporter import CSVExporter
    from src.utils.visualization import Visualization
    from src.core.data_loader import DataLoader
    from src.utils.validators import Validators
    FRAMEWORK_AVAILABLE = True
    print("✓ Framework components loaded successfully")
except ImportError as e:
    print(f"✗ Framework components not available: {e}")
    print("Please ensure the framework is properly set up.")
    FRAMEWORK_AVAILABLE = False

def create_sample_classification_data():
    """Load sample classification evaluation data from CSV file."""
    
    # Load data from CSV file
    csv_path = Path(__file__).parent.parent / "examples" / "sample_classification_data.csv"
    
    try:
        df = pd.read_csv(csv_path)
        print(f"✓ Loaded classification data from: {csv_path}")
        print(f"  Data shape: {df.shape}")
        
        # Extract data columns
        y_true = df['y_true'].tolist()
        y_pred = df['y_pred'].tolist()
        
        # Extract probability columns (prob_class_0, prob_class_1, prob_class_2)
        prob_columns = [col for col in df.columns if col.startswith('prob_class_')]
        y_proba = df[prob_columns].values.tolist()
        
        # Determine unique classes for proper task separation
        unique_classes = sorted(df['y_true'].unique())
        n_classes = len(unique_classes)
        
        # Create sample data structure based on the actual data
        sample_data = {}
        
        if n_classes == 2:
            # Binary classification - filter for binary classes only
            binary_mask = df['y_true'].isin([0, 1])
            binary_df = df[binary_mask]
            
            sample_data['binary_classification'] = {
                'y_true': binary_df['y_true'].tolist(),
                'y_pred': binary_df['y_pred'].tolist(),
                'y_proba': binary_df[['prob_class_0', 'prob_class_1']].values.tolist()
            }
        elif n_classes == 3:
            # Multi-class classification (3 classes)
            sample_data['multiclass_classification'] = {
                'y_true': y_true,
                'y_pred': y_pred,
                'y_proba': y_proba
            }
        else:
            # General multi-class - use all data
            sample_data['multiclass_classification'] = {
                'y_true': y_true,
                'y_pred': y_pred,
                'y_proba': y_proba
            }
        
        print(f"  Classes found: {unique_classes}")
        print(f"  Tasks created: {list(sample_data.keys())}")
        
    except FileNotFoundError:
        print(f"⚠ CSV file not found: {csv_path}")
        print("  Falling back to hardcoded sample data...")
        
        # Fallback to original hardcoded data
        sample_data = {
            'binary_classification': {
                'y_true': [1, 0, 1, 1, 0, 1, 0, 0, 1, 1],
                'y_pred': [1, 0, 1, 0, 0, 1, 0, 1, 1, 1],
                'y_proba': [
                    [0.1, 0.9], [0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.8, 0.2],
                    [0.1, 0.9], [0.7, 0.3], [0.4, 0.6], [0.15, 0.85], [0.05, 0.95]
                ]
            },
            'multiclass_classification': {
                'y_true': [0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
                'y_pred': [0, 1, 2, 0, 2, 2, 0, 1, 1, 0],
                'y_proba': [
                    [0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7],
                    [0.9, 0.05, 0.05], [0.3, 0.4, 0.3], [0.1, 0.1, 0.8],
                    [0.85, 0.1, 0.05], [0.25, 0.65, 0.1], [0.2, 0.6, 0.2],
                    [0.75, 0.15, 0.1]
                ]
            }
        }
    
    return sample_data

def run_comprehensive_classification_evaluation(y_true, y_pred, y_proba, task_type="binary",
                                              enable_csv_export=True, enable_json_export=False,
                                              output_dir="results"):
    """
    Run a comprehensive evaluation of classification model outputs.
    
    Args:
        y_true: List of true labels
        y_pred: List of predicted labels
        y_proba: List of prediction probabilities
        task_type: Type of classification task (binary, multiclass)
        enable_csv_export: Whether to export results to CSV format
        enable_json_export: Whether to export results to JSON format
        output_dir: Directory to store output files (default: "results")
    
    Returns:
        Dictionary containing evaluation results
    """
    
    print(f"\n{'='*80}")
    print(f"CLASSIFICATION EVALUATION: {task_type.upper()}")
    print(f"{'='*80}")
    
    if not FRAMEWORK_AVAILABLE:
        print("Framework not available - running basic evaluation only")
        return run_basic_classification_evaluation(y_true, y_pred)
    
    try:
        # 1. Configure evaluation
        config_manager = ConfigManager()
        # Load classification-specific configuration if available
        config_path = Path(__file__).parent.parent / "configs" / "classification_config.yaml"
        if config_path.exists():
            config_manager.load_config(str(config_path))
        
        # 2. Initialize evaluator
        evaluator = ClassificationEvaluator(config=config_manager.to_dict())
        
        # 3. Prepare data for evaluation
        print(f"Evaluating {len(y_true)} samples...")
        
        # Set up data directly on the evaluator (similar to GenerativeEvaluator pattern)
        evaluator.y_true = np.array(y_true)
        evaluator.y_pred = np.array(y_pred)
        evaluator.y_proba = np.array(y_proba) if y_proba is not None else None
        
        # Set up classes and other attributes needed for compute_metrics
        evaluator.classes = np.unique(np.concatenate([y_true, y_pred]))
        evaluator.n_classes = len(evaluator.classes)
        evaluator.is_binary = evaluator.n_classes == 2
        evaluator.is_validated = True  # Mark as validated for compute_metrics
        
        # Run comprehensive evaluation
        results = evaluator.compute_metrics()
        
        # 4. Display detailed results
        reporter = ConsoleReporter()
        print("\n" + "="*60)
        print("DETAILED EVALUATION RESULTS")
        print("="*60)
        
        # Print metrics if available
        if results:
            # Display results manually since ConsoleReporter methods vary
            print(f"\nOverall Metrics:")
            for category, metrics in results.items():
                print(f"\n{category.upper().replace('_', ' ')}:")
                if isinstance(metrics, dict):
                    for metric_name, value in metrics.items():
                        if isinstance(value, (int, float)):
                            if isinstance(value, float):
                                print(f"  {metric_name}: {value:.4f}")
                            else:
                                print(f"  {metric_name}: {value}")
                        elif isinstance(value, dict) and len(str(value)) < 100:
                            print(f"  {metric_name}: {value}")
                else:
                    print(f"  {metrics}")
        
        # 5. Export results (configurable)
        output_files = []
        
        if enable_csv_export or enable_json_export:
            # Create output directory if it doesn't exist
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            if enable_csv_export:
                exporter = CSVExporter()
                csv_file = output_path / f"classification_evaluation_{task_type}.csv"
                exporter.export_detailed_results(results, csv_file)
                output_files.append(str(csv_file))
                print(f"\n✓ CSV results exported to: {csv_file}")
            
            if enable_json_export:
                import json
                json_file = output_path / f"classification_evaluation_{task_type}.json"
                with open(json_file, 'w') as f:
                    json.dump(results, f, indent=2, default=str)
                output_files.append(str(json_file))
                print(f"\n✓ JSON results exported to: {json_file}")
        else:
            print(f"\n⚠ Export disabled - results available in memory only")
        
        # 6. Generate sample analysis
        print(f"\nSample Analysis:")
        print("-" * 40)
        correct_predictions = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
        accuracy = correct_predictions / len(y_true)
        print(f"Accuracy: {accuracy:.3f} ({correct_predictions}/{len(y_true)})")
        
        return results
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        print("Falling back to basic evaluation...")
        return run_basic_classification_evaluation(y_true, y_pred)

def run_basic_classification_evaluation(y_true, y_pred):
    """Basic classification evaluation without framework dependencies."""
    
    print("\nRunning basic classification evaluation...")
    
    # Basic metrics calculation
    correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
    total = len(y_true)
    accuracy = correct / total if total > 0 else 0.0
    
    # Count unique labels
    unique_true = len(set(y_true))
    unique_pred = len(set(y_pred))
    
    metrics = {
        'total_samples': total,
        'correct_predictions': correct,
        'accuracy': accuracy,
        'unique_true_labels': unique_true,
        'unique_pred_labels': unique_pred
    }
    
    # Display results
    print(f"\nBasic Evaluation Results:")
    print(f"  Total Samples: {metrics['total_samples']}")
    print(f"  Correct Predictions: {metrics['correct_predictions']}")
    print(f"  Accuracy: {metrics['accuracy']:.3f}")
    print(f"  Unique True Labels: {metrics['unique_true_labels']}")
    print(f"  Unique Predicted Labels: {metrics['unique_pred_labels']}")
    
    return {'basic_metrics': metrics}

def run_multi_task_classification_evaluation(enable_csv_export=True, enable_json_export=False,
                                            output_dir="results"):
    """
    Run evaluation across multiple classification tasks.
    
    Args:
        enable_csv_export: Whether to export results to CSV format
        enable_json_export: Whether to export results to JSON format
        output_dir: Directory to store output files
    """
    
    print("\n" + "="*80)
    print("MULTI-TASK CLASSIFICATION EVALUATION WORKFLOW")
    print("="*80)
    
    # Create sample data
    sample_data = create_sample_classification_data()
    
    all_results = {}
    
    # Evaluate each task
    for task_type, data in sample_data.items():
        try:
            results = run_comprehensive_classification_evaluation(
                data['y_true'],
                data['y_pred'],
                data['y_proba'],
                task_type,
                enable_csv_export=enable_csv_export,
                enable_json_export=enable_json_export,
                output_dir=output_dir
            )
            all_results[task_type] = results
            
        except Exception as e:
            print(f"Error evaluating {task_type}: {e}")
            continue
    
    # Summary across tasks
    print(f"\n{'='*80}")
    print("MULTI-TASK EVALUATION SUMMARY")
    print(f"{'='*80}")
    
    for task_type, results in all_results.items():
        print(f"\n{task_type.upper().replace('_', ' ')} Task:")
        if 'basic_metrics' in results and 'total_samples' in results['basic_metrics']:
            # This is from the fallback basic evaluation
            metrics = results['basic_metrics']
            print(f"  - Samples: {metrics['total_samples']}")
            print(f"  - Accuracy: {metrics['accuracy']:.3f}")
            print(f"  - Labels: {metrics['unique_true_labels']}")
        elif 'basic_metrics' in results:
            # This is from the advanced ClassificationEvaluator
            metrics = results['basic_metrics']
            sample_data = create_sample_classification_data()
            n_samples = len(sample_data[task_type]['y_true'])
            print(f"  - Samples: {n_samples}")
            print(f"  - Accuracy: {metrics['accuracy']:.3f}")
            if 'probabilistic_metrics' in results:
                if 'roc_auc' in results['probabilistic_metrics']:
                    print(f"  - ROC-AUC: {results['probabilistic_metrics']['roc_auc']:.3f}")
                elif 'roc_auc_ovr' in results['probabilistic_metrics']:
                    print(f"  - ROC-AUC (OvR): {results['probabilistic_metrics']['roc_auc_ovr']:.3f}")
            print(f"  - Advanced metrics: Available")
        elif results:
            print(f"  - Basic metrics calculated")
    
    print(f"\n✓ Multi-task evaluation completed!")
    return all_results

def validate_classification_data():
    """Validate sample data for classification evaluation."""
    
    print("\n" + "="*60)
    print("DATA VALIDATION")
    print("="*60)
    
    sample_data = create_sample_classification_data()
    
    for task_type, data in sample_data.items():
        y_true = data['y_true']
        y_pred = data['y_pred']
        y_proba = data['y_proba']
        
        print(f"\n{task_type.upper().replace('_', ' ')} Task:")
        print(f"  ✓ True labels: {len(y_true)} samples")
        print(f"  ✓ Predictions: {len(y_pred)} samples")
        print(f"  ✓ Probabilities: {len(y_proba)} samples")
        print(f"  ✓ Length match: {len(y_true) == len(y_pred) == len(y_proba)}")
        
        # Sample validation
        unique_true = len(set(y_true))
        unique_pred = len(set(y_pred))
        print(f"  - Unique true labels: {unique_true}")
        print(f"  - Unique predicted labels: {unique_pred}")
        print(f"  - Label range: {min(y_true)} to {max(y_true)}")

def main():
    """Main function to run the complete classification evaluation workflow."""
    
    print("AI EVALUATION FRAMEWORK - CLASSIFICATION MODEL WORKFLOW")
    print("="*80)
    
    # Configuration options - modify these to control output behavior
    ENABLE_CSV_EXPORT = False      # Set to False to disable CSV export
    ENABLE_JSON_EXPORT = True    # Set to True to enable JSON export
    OUTPUT_DIR = f"results/classification_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # Directory for output files
    
    print(f"\nConfiguration:")
    print(f"  CSV Export: {'✓ Enabled' if ENABLE_CSV_EXPORT else '✗ Disabled'}")
    print(f"  JSON Export: {'✓ Enabled' if ENABLE_JSON_EXPORT else '✗ Disabled'}")
    print(f"  Output Directory: {OUTPUT_DIR}")
    
    try:

        # 1. Validate data
        validate_classification_data()
        
        # 2. Run multi-task evaluation
        results = run_multi_task_classification_evaluation(
            enable_csv_export=ENABLE_CSV_EXPORT,
            enable_json_export=ENABLE_JSON_EXPORT,
            output_dir=OUTPUT_DIR
        )
        
        # # 3. Framework status
        # if FRAMEWORK_AVAILABLE:
        #     print(f"\n✓ Framework Status: Fully operational")
        #     print(f"✓ Advanced metrics: Available")
        #     print(f"✓ CSV Export: {'Enabled' if ENABLE_CSV_EXPORT else 'Disabled'}")
        #     print(f"✓ JSON Export: {'Enabled' if ENABLE_JSON_EXPORT else 'Disabled'}")
        #     print(f"✓ Output Directory: {OUTPUT_DIR}")
        #     print(f"✓ Visualization: Available")
        # else:
        #     print(f"\n⚠ Framework Status: Limited (basic metrics only)")
        #     print(f"⚠ Install dependencies: pip install -r requirements.txt")
        #     print(f"⚠ Check setup: python setup.py")
        
        # print(f"\n{'='*80}")
        # print("CLASSIFICATION EVALUATION WORKFLOW COMPLETED")
        # print(f"{'='*80}")
        
        return results
        
    except Exception as e:
        print(f"\nError in workflow: {e}")
        return None


if __name__ == "__main__":
    results = main()
    
    # if results:
    #     print(f"\n🎉 Workflow completed successfully!")
    #     sample_data = create_sample_classification_data()
    #     total_samples = sum(len(data['y_true']) for data in sample_data.values())
    #     print(f"📊 Evaluated {total_samples} classification samples")
    # else:
    #     print(f"\n❌ Workflow encountered errors")
    #     sys.exit(1)