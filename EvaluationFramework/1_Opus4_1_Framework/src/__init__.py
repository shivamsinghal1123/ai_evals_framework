"""
AI Evaluation Framework - Core Package
=====================================

A modular, extensible AI evaluation framework for both classification 
and generative AI models.
"""

import sys
import os

# Add the src directory to Python path to enable relative imports
_src_path = os.path.dirname(os.path.abspath(__file__))
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

__version__ = "1.0.0"
__author__ = "AI Evaluation Framework Team"
__email__ = "contact@aievalframework.com"

# Import with error handling
try:
    from .core import BaseEvaluator, ConfigManager, DataLoader
    from .evaluators import ClassificationEvaluator, GenerativeEvaluator
    from .metrics import MetricRegistry
    
    __all__ = [
        "BaseEvaluator",
        "ConfigManager", 
        "DataLoader",
        "ClassificationEvaluator",
        "GenerativeEvaluator",
        "MetricRegistry"
    ]
except ImportError as e:
    print(f"Warning: Some framework components could not be imported: {e}")
    __all__ = []