#!/usr/bin/env python3
"""
Test script to verify framework imports work properly
"""

import sys
from pathlib import Path

# Add the src directory to Python path
framework_path = Path(__file__).parent / "src"
if str(framework_path) not in sys.path:
    sys.path.insert(0, str(framework_path))

print(f"Testing framework imports from: {framework_path}")
print("=" * 50)

# Test individual component imports
components = [
    ("core.base_evaluator", "BaseEvaluator"),
    ("core.config_manager", "ConfigManager"),
    ("core.data_loader", "DataLoader"),
    ("evaluators.classification_evaluator", "ClassificationEvaluator"),
    ("evaluators.generative_evaluator", "GenerativeEvaluator"),
    ("metrics.metric_registry", "MetricRegistry"),
    ("metrics.classification_metrics", "ClassificationMetrics"),
    ("metrics.generative_metrics", "GenerativeMetrics"),
    ("output.console_reporter", "ConsoleReporter"),
    ("output.csv_exporter", "CSVExporter"),
]

success_count = 0
total_count = len(components)

for module_name, class_name in components:
    try:
        module = __import__(module_name, fromlist=[class_name])
        class_obj = getattr(module, class_name)
        print(f"✓ {module_name}.{class_name} - SUCCESS")
        success_count += 1
    except ImportError as e:
        print(f"✗ {module_name}.{class_name} - FAILED: {e}")
    except AttributeError as e:
        print(f"✗ {module_name}.{class_name} - MISSING CLASS: {e}")

print("=" * 50)
print(f"Import Results: {success_count}/{total_count} components imported successfully")

if success_count == total_count:
    print("🎉 All framework components imported successfully!")
else:
    print(f"⚠️  {total_count - success_count} components failed to import")

# Test main package import
try:
    import src
    print("✓ Main package 'src' import - SUCCESS")
except ImportError as e:
    print(f"✗ Main package 'src' import - FAILED: {e}")