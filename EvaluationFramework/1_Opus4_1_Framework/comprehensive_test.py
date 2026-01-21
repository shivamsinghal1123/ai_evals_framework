#!/usr/bin/env python3
"""
Comprehensive Framework Test
============================

This script tests all major components of the AI Evaluation Framework
to ensure everything works correctly after fixing import issues.
"""

import sys
from pathlib import Path

# Add the src directory to Python path
framework_path = Path(__file__).parent / "src"
if str(framework_path) not in sys.path:
    sys.path.insert(0, str(framework_path))

import pandas as pd
import numpy as np

def test_framework_components():
    """Test that all framework components can be imported and instantiated."""
    print("COMPREHENSIVE FRAMEWORK TEST")
    print("=" * 60)
    
    success_count = 0
    total_tests = 0
    
    # Test 1: Import all core components
    print("\n1. Testing Core Components...")
    try:
        from src.core.base_evaluator import BaseEvaluator
        from src.core.config_manager import ConfigManager  
        from src.core.data_loader import DataLoader
        print("   ✓ Core components imported successfully")
        success_count += 1
    except ImportError as e:
        print(f"   ✗ Core components failed: {e}")
    total_tests += 1
    
    # Test 2: Import evaluators
    print("\n2. Testing Evaluators...")
    try:
        from src.evaluators.classification_evaluator import ClassificationEvaluator
        from src.evaluators.generative_evaluator import GenerativeEvaluator
        from src.evaluators.custom_metrics import CustomMetrics
        print("   ✓ Evaluators imported successfully")
        success_count += 1
    except ImportError as e:
        print(f"   ✗ Evaluators failed: {e}")
    total_tests += 1
    
    # Test 3: Import metrics
    print("\n3. Testing Metrics...")
    try:
        from src.metrics.classification_metrics import ClassificationMetrics
        from src.metrics.generative_metrics import GenerativeMetrics
        from src.metrics.metric_registry import MetricRegistry
        print("   ✓ Metrics imported successfully")
        success_count += 1
    except ImportError as e:
        print(f"   ✗ Metrics failed: {e}")
    total_tests += 1
    
    # Test 4: Import output components
    print("\n4. Testing Output Components...")
    try:
        from src.output.console_reporter import ConsoleReporter
        from src.output.csv_exporter import CSVExporter
        print("   ✓ Output components imported successfully")
        success_count += 1
    except ImportError as e:
        print(f"   ✗ Output components failed: {e}")
    total_tests += 1
    
    # Test 5: Import utilities
    print("\n5. Testing Utilities...")
    try:
        from src.utils.validators import Validators
        from src.utils.logger import Logger
        from src.utils.visualization import Visualization
        print("   ✓ Utilities imported successfully")
        success_count += 1
    except ImportError as e:
        print(f"   ✗ Utilities failed: {e}")
    total_tests += 1
    
    # Test 6: Test basic functionality
    print("\n6. Testing Basic Functionality...")
    try:
        # Create simple data for testing
        np.random.seed(42)
        y_true = np.random.randint(0, 3, 50)
        y_pred = np.random.randint(0, 3, 50)
        
        # Test classification metrics
        from src.metrics.classification_metrics import ClassificationMetrics
        clf_metrics = ClassificationMetrics()
        basic_metrics = clf_metrics.calculate_basic_metrics(y_true, y_pred)
        accuracy = basic_metrics['accuracy']
        
        # Test console reporter
        from src.output.console_reporter import ConsoleReporter
        reporter = ConsoleReporter()
        
        print(f"   ✓ Basic functionality working (accuracy: {accuracy:.3f})")
        success_count += 1
    except Exception as e:
        print(f"   ✗ Basic functionality failed: {e}")
    total_tests += 1
    
    # Test 7: Test cross-component interaction
    print("\n7. Testing Cross-Component Interaction...")
    try:
        from src.evaluators.classification_evaluator import ClassificationEvaluator
        from src.core.config_manager import ConfigManager
        
        # This tests that evaluators can import from core without issues
        config_mgr = ConfigManager()
        # Create a simple config dict
        config = config_mgr.to_dict() if hasattr(config_mgr, 'to_dict') else {}
        evaluator = ClassificationEvaluator(config=config)
        
        print("   ✓ Cross-component interaction working")
        success_count += 1
    except Exception as e:
        print(f"   ✗ Cross-component interaction failed: {e}")
    total_tests += 1
    
    # Summary
    print("\n" + "=" * 60)
    print(f"TEST RESULTS: {success_count}/{total_tests} tests passed")
    
    if success_count == total_tests:
        print("🎉 ALL TESTS PASSED! Framework is working correctly.")
        return True
    else:
        print(f"⚠️  {total_tests - success_count} tests failed.")
        return False

if __name__ == "__main__":
    success = test_framework_components()
    sys.exit(0 if success else 1)