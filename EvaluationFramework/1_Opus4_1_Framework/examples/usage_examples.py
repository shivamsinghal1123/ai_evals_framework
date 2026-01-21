"""
Usage Examples - AI Evaluation Framework
========================================

This module provides examples of how to use the AI Evaluation Framework
for different types of model evaluation tasks.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np

try:
    from src.core.config_manager import ConfigManager
    from src.evaluators.classification_evaluator import ClassificationEvaluator
    from src.evaluators.generative_evaluator import GenerativeEvaluator
    from src.evaluators.custom_metrics import CustomMetrics
    from src.output.console_reporter import ConsoleReporter
    FRAMEWORK_AVAILABLE = True
except ImportError as e:
    print(f"Framework components not available: {e}")
    print("Running examples with basic functionality only.")
    FRAMEWORK_AVAILABLE = False


def example_simple_classification():
    """Simple classification example without complex dependencies."""
    print("="*60)
    print("SIMPLE CLASSIFICATION EXAMPLE")
    print("="*60)
    
    try:
        # Create simple synthetic data
        np.random.seed(42)
        n_samples = 100
        
        # Generate binary classification data
        y_true = np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4])
        y_pred = y_true.copy()
        
        # Add some errors (15% error rate)
        error_indices = np.random.choice(n_samples, size=15, replace=False)
        y_pred[error_indices] = 1 - y_pred[error_indices]  # Flip predictions
        
        # Calculate basic metrics
        accuracy = np.mean(y_true == y_pred)
        
        # Manual calculation of precision, recall, F1
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"Dataset: {n_samples} samples")
        print(f"True class distribution: {np.bincount(y_true)}")
        print(f"Predicted class distribution: {np.bincount(y_pred)}")
        print("\nBasic Metrics:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
    except Exception as e:
        print(f"Error in simple classification example: {e}")
        return None


def example_simple_generative():
    """Simple generative evaluation example."""
    print("="*60)
    print("SIMPLE GENERATIVE EVALUATION EXAMPLE")
    print("="*60)
    
    try:
        # Sample reference and prediction texts
        references = [
            "The cat sat on the mat.",
            "I love programming in Python.",
            "The weather is nice today.",
            "Machine learning is fascinating.",
            "She walked to the store."
        ]
        
        predictions = [
            "The cat was sitting on the mat.",
            "I enjoy coding with Python.",
            "Today has beautiful weather.",
            "AI and ML are very interesting.",
            "She went to the shop on foot."
        ]
        
        # Calculate simple text similarity metrics
        def calculate_word_overlap(ref, pred):
            ref_words = set(ref.lower().split())
            pred_words = set(pred.lower().split())
            
            intersection = len(ref_words & pred_words)
            union = len(ref_words | pred_words)
            
            jaccard = intersection / union if union > 0 else 0
            return jaccard
        
        def calculate_length_ratio(ref, pred):
            return min(len(pred), len(ref)) / max(len(pred), len(ref))
        
        # Calculate metrics for each pair
        jaccard_scores = []
        length_ratios = []
        
        print("Text Similarity Analysis:")
        print("-" * 40)
        
        for i, (ref, pred) in enumerate(zip(references, predictions)):
            jaccard = calculate_word_overlap(ref, pred)
            length_ratio = calculate_length_ratio(ref, pred)
            
            jaccard_scores.append(jaccard)
            length_ratios.append(length_ratio)
            
            print(f"Example {i+1}:")
            print(f"  Reference: {ref}")
            print(f"  Prediction: {pred}")
            print(f"  Word Overlap (Jaccard): {jaccard:.4f}")
            print(f"  Length Ratio: {length_ratio:.4f}")
            print()
        
        # Average metrics
        avg_jaccard = np.mean(jaccard_scores)
        avg_length_ratio = np.mean(length_ratios)
        
        print("Average Metrics:")
        print(f"  Average Word Overlap: {avg_jaccard:.4f}")
        print(f"  Average Length Ratio: {avg_length_ratio:.4f}")
        
        return {
            'avg_word_overlap': avg_jaccard,
            'avg_length_ratio': avg_length_ratio,
            'individual_scores': {
                'jaccard_scores': jaccard_scores,
                'length_ratios': length_ratios
            }
        }
        
    except Exception as e:
        print(f"Error in simple generative example: {e}")
        return None


def example_data_validation():
    """Example of data validation and preprocessing."""
    print("="*60)
    print("DATA VALIDATION EXAMPLE")
    print("="*60)
    
    try:
        # Check if sample data files exist
        sample_dir = Path(__file__).parent
        
        classification_file = sample_dir / "sample_classification_data.csv"
        generative_file = sample_dir / "sample_generative_data.csv"
        
        print("Checking sample data files:")
        
        if classification_file.exists():
            df_class = pd.read_csv(classification_file)
            print(f"✅ Classification data: {len(df_class)} rows, columns: {list(df_class.columns)}")
            print(f"   Sample: {df_class.head(2).to_dict('records')}")
        else:
            print("❌ Classification data file not found")
        
        if generative_file.exists():
            df_gen = pd.read_csv(generative_file)
            print(f"✅ Generative data: {len(df_gen)} rows, columns: {list(df_gen.columns)}")
            print(f"   Sample: {df_gen.head(2).to_dict('records')}")
        else:
            print("❌ Generative data file not found")
        
        # Check configuration files
        config_dir = Path(__file__).parent.parent / "configs"
        print(f"\nChecking configuration directory: {config_dir}")
        
        if config_dir.exists():
            config_files = list(config_dir.glob("*.yaml"))
            print(f"✅ Found {len(config_files)} config files:")
            for config_file in config_files:
                print(f"   - {config_file.name}")
        else:
            print("❌ Configuration directory not found")
        
        return True
        
    except Exception as e:
        print(f"Error in data validation: {e}")
        return False


def run_all_examples():
    """Run all available examples."""
    print("AI EVALUATION FRAMEWORK - USAGE EXAMPLES")
    print("========================================")
    
    examples_run = 0
    examples_successful = 0
    
    try:
        print("\n1. Running Simple Classification Example...")
        examples_run += 1
        result = example_simple_classification()
        if result is not None:
            examples_successful += 1
        
        print("\n2. Running Simple Generative Example...")
        examples_run += 1
        result = example_simple_generative()
        if result is not None:
            examples_successful += 1
        
        print("\n3. Running Data Validation Example...")
        examples_run += 1
        result = example_data_validation()
        if result:
            examples_successful += 1
        
        print("\n" + "="*60)
        print(f"EXAMPLES COMPLETED: {examples_successful}/{examples_run} successful")
        print("="*60)
        
        if examples_successful == examples_run:
            print("🎉 All examples ran successfully!")
            print("\nNext steps:")
            print("- Install dependencies: pip install -r requirements.txt")
            print("- Run setup script: python setup.py")
            print("- Try the full framework features")
        else:
            print("⚠️ Some examples had issues. Check error messages above.")
        
    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        print("This might be due to missing dependencies or configuration issues.")


if __name__ == "__main__":
    run_all_examples()