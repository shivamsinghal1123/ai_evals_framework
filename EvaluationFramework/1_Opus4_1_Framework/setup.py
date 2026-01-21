#!/usr/bin/env python3
"""
AI Evaluation Framework Setup Script

This script sets up the AI Evaluation Framework by:
1. Installing required dependencies
2. Verifying installation
3. Running example evaluations
4. Generating sample reports

Usage:
    python setup.py [--install-deps] [--run-examples] [--verbose]
"""

import sys
import subprocess
import os
from pathlib import Path

def install_dependencies():
    """Install required Python packages"""
    print("📦 Installing dependencies...")
    
    requirements_file = Path(__file__).parent / "requirements.txt"
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", str(requirements_file)
        ])
        print("✅ Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def verify_installation():
    """Verify that all required packages are installed"""
    print("🔍 Verifying installation...")
    
    required_packages = [
        "pandas", "numpy", "scikit-learn", "matplotlib", 
        "seaborn", "nltk", "rouge-score", "pyyaml"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        return False
    else:
        print("✅ All packages are installed!")
        return True

def download_nltk_data():
    """Download required NLTK data"""
    print("📚 Downloading NLTK data...")
    
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("✅ NLTK data downloaded!")
        return True
    except Exception as e:
        print(f"⚠️  NLTK data download failed: {e}")
        return False

def run_example_classification():
    """Run classification evaluation example"""
    print("🔬 Running classification evaluation example...")
    
    try:
        # Add the src directory to Python path
        src_path = Path(__file__).parent / "src"
        sys.path.insert(0, str(src_path))
        
        from evaluators.classification_evaluator import ClassificationEvaluator
        import pandas as pd
        
        # Load sample data
        data_path = Path(__file__).parent / "examples" / "sample_classification_data.csv"
        data = pd.read_csv(data_path)
        
        # Create evaluator
        evaluator = ClassificationEvaluator()
        
        # Load and evaluate
        evaluator.load_data(data)
        metrics = evaluator.compute_metrics()
        
        print("📊 Classification metrics computed:")
        print(f"  - Accuracy: {metrics.get('accuracy', 'N/A'):.4f}")
        print(f"  - F1 Score (macro): {metrics.get('f1_macro', 'N/A'):.4f}")
        print(f"  - Precision (macro): {metrics.get('precision_macro', 'N/A'):.4f}")
        print(f"  - Recall (macro): {metrics.get('recall_macro', 'N/A'):.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Classification example failed: {e}")
        return False

def run_example_generative():
    """Run generative evaluation example"""
    print("📝 Running generative evaluation example...")
    
    try:
        # Add the src directory to Python path
        src_path = Path(__file__).parent / "src"
        sys.path.insert(0, str(src_path))
        
        from evaluators.generative_evaluator import GenerativeEvaluator
        import pandas as pd
        
        # Load sample data
        data_path = Path(__file__).parent / "examples" / "sample_generative_data.csv"
        data = pd.read_csv(data_path)
        
        # Create evaluator
        evaluator = GenerativeEvaluator()
        
        # Load and evaluate
        evaluator.load_data(data)
        metrics = evaluator.compute_metrics()
        
        print("📊 Generative metrics computed:")
        print(f"  - BLEU Score: {metrics.get('bleu_score', 'N/A'):.4f}")
        print(f"  - ROUGE-1 F1: {metrics.get('rouge_1_f1', 'N/A'):.4f}")
        print(f"  - ROUGE-L F1: {metrics.get('rouge_l_f1', 'N/A'):.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Generative example failed: {e}")
        return False

def create_sample_report():
    """Create a sample evaluation report"""
    print("📋 Creating sample report...")
    
    try:
        # Add the src directory to Python path
        src_path = Path(__file__).parent / "src"
        sys.path.insert(0, str(src_path))
        
        from core.config_manager import ConfigManager
        
        # Load configuration
        config_manager = ConfigManager()
        config_path = Path(__file__).parent / "configs" / "classification_config.yaml"
        config = config_manager.load_config(str(config_path))
        
        # Create output directory
        output_dir = Path(__file__).parent / "results" / "setupverification"
        output_dir.mkdir(exist_ok=True)
        
        # Create a simple report file
        report_path = output_dir / "setup_verification_report.txt"
        with open(report_path, 'w') as f:
            f.write("AI Evaluation Framework - Setup Verification Report\n")
            f.write("=" * 50 + "\n\n")
            f.write("Framework successfully set up and tested!\n\n")
            f.write("Available Evaluators:\n")
            f.write("- ClassificationEvaluator\n")
            f.write("- GenerativeEvaluator\n\n")
            f.write("Configuration loaded successfully\n")
            f.write(f"Report generated at: {report_path}\n")
        
        print(f"✅ Sample report created: {report_path}")
        return True
        
    except Exception as e:
        print(f"❌ Report creation failed: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 AI Evaluation Framework Setup")
    print("=" * 40)
    
    # Parse arguments
    install_deps = "--install-deps" in sys.argv
    run_examples = "--run-examples" in sys.argv
    verbose = "--verbose" in sys.argv
    
    # If no arguments, run everything
    if not any([install_deps, run_examples]):
        install_deps = run_examples = True
    
    success = True
    
    # Install dependencies
    if install_deps:
        if not install_dependencies():
            success = False
        
        if not verify_installation():
            success = False
        
        if not download_nltk_data():
            success = False
    
    # Run examples
    if run_examples and success:
        if not run_example_classification():
            success = False
        
        if not run_example_generative():
            success = False
        
        if not create_sample_report():
            success = False
    
    # Final status
    print("\n" + "=" * 40)
    if success:
        print("🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Explore the examples/ directory")
        print("2. Modify configs/ for your use case")
        print("3. Run: python main.py --config configs/your_config.yaml")
        print("4. Check the documentation in README.md")
    else:
        print("❌ Setup encountered errors. Please check the output above.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())