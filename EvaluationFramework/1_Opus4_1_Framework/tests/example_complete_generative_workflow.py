#!/usr/bin/env python3
"""
Example - Complete Generative AI Evaluation Workflow
====================================================

This script demonstrates a complete end-to-end workflow for evaluating 
generative AI models using the AI Evaluation Framework. It covers text 
generation tasks like summarization, translation, question answering, 
and creative writing.

Usage:
    python tests/example_complete_generative_workflow.py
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
    from src.evaluators.generative_evaluator import GenerativeEvaluator
    from src.metrics.generative_metrics import GenerativeMetrics
    from src.output.console_reporter import ConsoleReporter
    from src.output.csv_exporter import CSVExporter
    from src.utils.visualization import Visualization
    from src.core.data_loader import DataLoader
    from src.utils.validators import Validators
    from src.output.csv_exporter import CSVExporter
    FRAMEWORK_AVAILABLE = True
    print("✓ Framework components loaded successfully")
except ImportError as e:
    print(f"✗ Framework components not available: {e}")
    print("Please ensure the framework is properly set up.")
    FRAMEWORK_AVAILABLE = False

def create_sample_generative_data():
    """Load sample generative evaluation data from CSV file."""
    
    # Load data from CSV file
    csv_path = Path(__file__).parent.parent / "examples" / "sample_generative_data.csv"
    
    try:
        df = pd.read_csv(csv_path)
        print(f"✓ Loaded generative data from: {csv_path}")
        print(f"  Data shape: {df.shape}")
        
        # Extract references and predictions from CSV
        references = df['reference'].tolist()
        predictions = df['prediction'].tolist()
        
        # Analyze the data to determine appropriate task categorization
        n_samples = len(references)
        avg_ref_length = np.mean([len(ref.split()) for ref in references])
        avg_pred_length = np.mean([len(pred.split()) for pred in predictions])
        
        print(f"  Samples: {n_samples}")
        print(f"  Avg reference length: {avg_ref_length:.1f} words")
        print(f"  Avg prediction length: {avg_pred_length:.1f} words")
        
        # Create sample data structure - use all data as a general text generation task
        # Since the CSV contains diverse examples, we'll categorize them as general generation
        sample_data = {
            'text_generation': {
                'references': references,
                'predictions': predictions
            }
        }
        
        # Optional: If you want to split into different tasks based on content analysis
        # You could analyze the text content to categorize into different task types
        # For now, we'll use all data as one comprehensive evaluation task
        
        print(f"  Tasks created: {list(sample_data.keys())}")
        
    except FileNotFoundError:
        print(f"⚠ CSV file not found: {csv_path}")
        print("  Falling back to hardcoded sample data...")
        
        # Fallback to original hardcoded data
        sample_data = {
            # Text Summarization Task
            'summarization': {
                'references': [
                    "The research paper presents a novel approach to machine learning that significantly improves accuracy while reducing computational costs.",
                    "Climate change poses serious threats to global ecosystems and requires immediate international cooperation and policy changes.",
                    "The new smartphone features advanced camera technology, longer battery life, and improved processing power for enhanced user experience.",
                    "Artificial intelligence is transforming healthcare by enabling better diagnosis, personalized treatment, and drug discovery processes.",
                    "Renewable energy sources like solar and wind power are becoming increasingly cost-effective alternatives to fossil fuels."
                ],
                'predictions': [
                    "Research shows new ML method improves accuracy and cuts costs.",
                    "Climate change threatens ecosystems, needs global cooperation.",
                    "New phone has better camera, battery, and faster processor.", 
                    "AI transforms healthcare through better diagnosis and treatment.",
                    "Solar and wind energy becoming cheaper than fossil fuels."
                ]
            },
            
            # Question Answering Task
            'question_answering': {
                'references': [
                    "The capital of France is Paris.",
                    "Machine learning is a subset of artificial intelligence.",
                    "Photosynthesis is the process by which plants convert sunlight into energy.",
                    "The human heart has four chambers.",
                    "Shakespeare wrote Romeo and Juliet in the late 16th century."
                ],
                'predictions': [
                    "Paris is the capital city of France.",
                    "Machine learning is a type of AI technology.",
                    "Plants use photosynthesis to turn light into energy.",
                    "A human heart contains four chambers.",
                    "Romeo and Juliet was written by Shakespeare in the 1590s."
                ]
            },
            
            # Creative Writing Task
            'creative_writing': {
                'references': [
                    "The old lighthouse stood majestically on the rocky cliff, its beacon cutting through the foggy night.",
                    "She discovered the ancient book hidden behind loose stones in the library wall.",
                    "The spaceship's engines hummed quietly as it approached the mysterious planet.",
                    "Thunder echoed across the mountains as the storm approached the village.",
                    "The robot companion helped the lonely astronaut maintain his sanity on the long journey."
                ],
                'predictions': [
                    "The lighthouse towered over the cliff, its light piercing the thick fog.",
                    "An old tome was found concealed within the library's stone wall.",
                    "The craft's motors whispered softly while nearing the unknown world.",
                    "Storm clouds brought thunder rolling through the mountain valleys.",
                    "The mechanical friend kept the astronaut company during his solitary voyage."
                ]
            }
        }
    except Exception as e:
        print(f"⚠ Error loading CSV: {e}")
        print("  Falling back to hardcoded sample data...")
        
        # Same fallback as above
        sample_data = {
            'text_generation': {
                'references': [
                    "The cat sat on the mat.",
                    "I love programming in Python.",
                    "The weather is nice today."
                ],
                'predictions': [
                    "The cat was sitting on the mat.",
                    "I enjoy coding with Python.",
                    "Today has beautiful weather."
                ]
            }
        }
    
    return sample_data

def run_comprehensive_generative_evaluation(references, predictions, task_type="general", 
                                          enable_csv_export=True, enable_json_export=False, 
                                          output_dir="results"):
    """
    Run a comprehensive evaluation of generative model outputs.
    
    Args:
        references: List of reference/ground truth texts
        predictions: List of model-generated texts
        task_type: Type of generative task (summarization, qa, creative, etc.)
        enable_csv_export: Whether to export results to CSV format
        enable_json_export: Whether to export results to JSON format
        output_dir: Directory to store output files (default: "results")
    
    Returns:
        Dictionary containing evaluation results
    """
    
    print(f"\n{'='*80}")
    print(f"GENERATIVE EVALUATION: {task_type.upper()}")
    print(f"{'='*80}")
    
    if not FRAMEWORK_AVAILABLE:
        print("Framework not available - running basic evaluation only")
        return run_basic_generative_evaluation(references, predictions)
    
    try:
        # 1. Configure evaluation
        config_manager = ConfigManager()
        # Load generative-specific configuration if available
        config_path = Path(__file__).parent.parent / "configs" / "generative_config.yaml"
        if config_path.exists():
            config_manager.load_config(str(config_path))
        
        # 2. Initialize evaluator
        evaluator = GenerativeEvaluator(config=config_manager.to_dict())
        
        # 3. Prepare data for evaluation
        print(f"Evaluating {len(references)} text pairs...")
        # Create a DataFrame with the required structure
        data = pd.DataFrame({
            'reference': references,
            'generated': predictions  # Use 'generated' as expected by GenerativeEvaluator
        })
        
        # Load data into evaluator (this sets the internal data)
        evaluator.data = data
        evaluator._extract_texts()  # Extract references and predictions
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
            print(f"\nOverall Metrics:")
            for category, metrics in results.items():
                print(f"\n{category.upper().replace('_', ' ')}:")
                if isinstance(metrics, dict):
                    for metric_name, value in metrics.items():
                        if isinstance(value, float):
                            print(f"  {metric_name}: {value:.4f}")
                        else:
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
                csv_file = output_path / f"generative_evaluation_{task_type}.csv"
                exporter.export_metrics(results, csv_file)
                output_files.append(str(csv_file))
                print(f"\n✓ CSV results exported to: {csv_file}")
            
            if enable_json_export:
                import json
                json_file = output_path / f"generative_evaluation_{task_type}.json"
                with open(json_file, 'w') as f:
                    json.dump(results, f, indent=2, default=str)
                output_files.append(str(json_file))
                print(f"\n✓ JSON results exported to: {json_file}")
        else:
            print(f"\n⚠ Export disabled - results available in memory only")
        
        # 6. Generate sample-by-sample analysis
        print(f"\nSample-by-Sample Analysis:")
        print("-" * 40)
        for i, (ref, pred) in enumerate(zip(references[:3], predictions[:3])):  # Show first 3
            print(f"\nSample {i+1}:")
            print(f"  Reference: {ref[:80]}{'...' if len(ref) > 80 else ''}")
            print(f"  Prediction: {pred[:80]}{'...' if len(pred) > 80 else ''}")
            
            # Calculate basic similarity
            words_ref = set(ref.lower().split())
            words_pred = set(pred.lower().split())
            jaccard = len(words_ref.intersection(words_pred)) / len(words_ref.union(words_pred))
            print(f"  Word Overlap (Jaccard): {jaccard:.3f}")
        
        return results
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        print("Falling back to basic evaluation...")
        return run_basic_generative_evaluation(references, predictions)

def run_basic_generative_evaluation(references, predictions):
    """Basic generative evaluation without framework dependencies."""
    
    print("\nRunning basic generative evaluation...")
    
    # Basic metrics calculation
    metrics = {
        'total_samples': len(references),
        'avg_reference_length': np.mean([len(ref.split()) for ref in references]),
        'avg_prediction_length': np.mean([len(pred.split()) for pred in predictions]),
        'length_ratio': 0.0,
        'word_overlap_jaccard': 0.0,
        'exact_matches': 0
    }
    
    # Calculate basic metrics
    if metrics['avg_reference_length'] > 0:
        metrics['length_ratio'] = metrics['avg_prediction_length'] / metrics['avg_reference_length']
    
    # Word overlap analysis
    jaccard_scores = []
    for ref, pred in zip(references, predictions):
        ref_words = set(ref.lower().split())
        pred_words = set(pred.lower().split())
        if len(ref_words.union(pred_words)) > 0:
            jaccard = len(ref_words.intersection(pred_words)) / len(ref_words.union(pred_words))
            jaccard_scores.append(jaccard)
        
        if ref.strip() == pred.strip():
            metrics['exact_matches'] += 1
    
    metrics['word_overlap_jaccard'] = np.mean(jaccard_scores) if jaccard_scores else 0.0
    
    # Display results
    print(f"\nBasic Evaluation Results:")
    print(f"  Total Samples: {metrics['total_samples']}")
    print(f"  Avg Reference Length: {metrics['avg_reference_length']:.1f} words")
    print(f"  Avg Prediction Length: {metrics['avg_prediction_length']:.1f} words")
    print(f"  Length Ratio: {metrics['length_ratio']:.3f}")
    print(f"  Average Word Overlap: {metrics['word_overlap_jaccard']:.3f}")
    print(f"  Exact Matches: {metrics['exact_matches']}")
    
    return {'basic_metrics': metrics}

def run_multi_task_evaluation(enable_csv_export=True, enable_json_export=False, 
                              output_dir="results"):
    """
    Run evaluation across multiple generative tasks.
    
    Args:
        enable_csv_export: Whether to export results to CSV format
        enable_json_export: Whether to export results to JSON format  
        output_dir: Directory to store output files
    """
    
    print("\n" + "="*80)
    print("MULTI-TASK GENERATIVE EVALUATION WORKFLOW")
    print("="*80)
    
    # Create sample data
    sample_data = create_sample_generative_data()
    
    all_results = {}
    
    # Evaluate each task
    for task_type, data in sample_data.items():
        try:
            results = run_comprehensive_generative_evaluation(
                data['references'], 
                data['predictions'], 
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
        print(f"\n{task_type.upper()} Task:")
        if 'basic_metrics' in results:
            metrics = results['basic_metrics']
            print(f"  - Samples: {metrics['total_samples']}")
            print(f"  - Avg Word Overlap: {metrics['word_overlap_jaccard']:.3f}")
            print(f"  - Length Ratio: {metrics['length_ratio']:.3f}")
        elif 'metrics' in results:
            print(f"  - Advanced metrics calculated")
    
    print(f"\n✓ Multi-task evaluation completed!")
    return all_results

def validate_generative_data():
    """Validate sample data for generative evaluation."""
    
    print("\n" + "="*60)
    print("DATA VALIDATION")
    print("="*60)
    
    sample_data = create_sample_generative_data()
    
    for task_type, data in sample_data.items():
        refs = data['references']
        preds = data['predictions']
        
        print(f"\n{task_type.upper()} Task:")
        print(f"  ✓ References: {len(refs)} samples")
        print(f"  ✓ Predictions: {len(preds)} samples")
        print(f"  ✓ Length match: {len(refs) == len(preds)}")
        
        # Sample validation
        avg_ref_len = np.mean([len(r) for r in refs])
        avg_pred_len = np.mean([len(p) for p in preds])
        print(f"  - Avg reference length: {avg_ref_len:.1f} chars")
        print(f"  - Avg prediction length: {avg_pred_len:.1f} chars")
        
        # Check for empty strings
        empty_refs = sum(1 for r in refs if not r.strip())
        empty_preds = sum(1 for p in preds if not p.strip())
        if empty_refs == 0 and empty_preds == 0:
            print(f"  ✓ No empty texts found")
        else:
            print(f"  ⚠ Found {empty_refs} empty references, {empty_preds} empty predictions")

def main():
    """Main function to run the complete generative evaluation workflow."""
    
    print("AI EVALUATION FRAMEWORK - GENERATIVE MODEL WORKFLOW")
    print("="*80)
    
    # Configuration options - modify these to control output behavior
    ENABLE_CSV_EXPORT = False      # Set to False to disable CSV export
    ENABLE_JSON_EXPORT = True    # Set to True to enable JSON export
    OUTPUT_DIR = f"results/generative_{datetime.now().strftime('%Y%m%d_%H%M%S')}"        # Directory for output files
    
    print(f"\nConfiguration:")
    print(f"  CSV Export: {'✓ Enabled' if ENABLE_CSV_EXPORT else '✗ Disabled'}")
    print(f"  JSON Export: {'✓ Enabled' if ENABLE_JSON_EXPORT else '✗ Disabled'}")
    print(f"  Output Directory: {OUTPUT_DIR}")
    
    try:
        # 1. Validate data
        validate_generative_data()
        
        # 2. Run multi-task evaluation
        results = run_multi_task_evaluation(
            enable_csv_export=ENABLE_CSV_EXPORT,
            enable_json_export=ENABLE_JSON_EXPORT,
            output_dir=OUTPUT_DIR
        )
        
        # 3. Framework status
        if FRAMEWORK_AVAILABLE:
            print(f"\n✓ Framework Status: Fully operational")
            print(f"✓ Advanced metrics: Available")
            print(f"✓ CSV Export: {'Enabled' if ENABLE_CSV_EXPORT else 'Disabled'}")
            print(f"✓ JSON Export: {'Enabled' if ENABLE_JSON_EXPORT else 'Disabled'}")
            print(f"✓ Output Directory: {OUTPUT_DIR}")
            print(f"✓ Visualization: Available")
        else:
            print(f"\n⚠ Framework Status: Limited (basic metrics only)")
            print(f"⚠ Install dependencies: pip install -r requirements.txt")
            print(f"⚠ Check setup: python setup.py")
        
        print(f"\n{'='*80}")
        print("GENERATIVE EVALUATION WORKFLOW COMPLETED")
        print(f"{'='*80}")
        
        return results
        
    except Exception as e:
        print(f"\nError in workflow: {e}")
        return None


if __name__ == "__main__":
    results = main()
    
    if results:
        print(f"\n🎉 Workflow completed successfully!")
        print(f"📊 Evaluated {sum(len(data['references']) for data in create_sample_generative_data().values())} text samples")
    else:
        print(f"\n❌ Workflow encountered errors")
        sys.exit(1)