"""
Validators - Data validation utilities
=====================================
"""

import numpy as np
import pandas as pd
from typing import Any, List, Dict, Optional, Union, Tuple
import logging
from pathlib import Path


class ValidationError(Exception):
    """Custom exception for validation errors."""
    pass


class Validators:
    """
    Collection of validation utilities for evaluation data and inputs.
    
    Provides comprehensive validation methods for different data types,
    formats, and evaluation scenarios.
    """
    
    def __init__(self):
        """Initialize validators."""
        self.logger = logging.getLogger(__name__)
    
    def validate_file_exists(self, filepath: Union[str, Path]) -> bool:
        """
        Validate that a file exists.
        
        Args:
            filepath: Path to file
            
        Returns:
            True if file exists
            
        Raises:
            ValidationError: If file doesn't exist
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise ValidationError(f"File does not exist: {filepath}")
        
        if not filepath.is_file():
            raise ValidationError(f"Path is not a file: {filepath}")
        
        return True
    
    def validate_file_format(self, filepath: Union[str, Path], 
                           allowed_formats: List[str]) -> bool:
        """
        Validate file format/extension.
        
        Args:
            filepath: Path to file
            allowed_formats: List of allowed file extensions (e.g., ['.csv', '.json'])
            
        Returns:
            True if format is valid
            
        Raises:
            ValidationError: If format is not allowed
        """
        filepath = Path(filepath)
        file_extension = filepath.suffix.lower()
        
        if file_extension not in [fmt.lower() for fmt in allowed_formats]:
            raise ValidationError(
                f"Unsupported file format '{file_extension}'. "
                f"Allowed formats: {allowed_formats}"
            )
        
        return True
    
    def validate_dataframe(self, df: pd.DataFrame, 
                          min_rows: int = 1,
                          required_columns: Optional[List[str]] = None) -> bool:
        """
        Validate pandas DataFrame.
        
        Args:
            df: DataFrame to validate
            min_rows: Minimum number of rows required
            required_columns: List of required column names
            
        Returns:
            True if DataFrame is valid
            
        Raises:
            ValidationError: If DataFrame is invalid
        """
        if df is None:
            raise ValidationError("DataFrame is None")
        
        if not isinstance(df, pd.DataFrame):
            raise ValidationError(f"Expected pandas DataFrame, got {type(df)}")
        
        if len(df) < min_rows:
            raise ValidationError(f"DataFrame has {len(df)} rows, minimum required: {min_rows}")
        
        if required_columns:
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValidationError(f"Missing required columns: {missing_columns}")
        
        return True
    
    def validate_classification_data(self, y_true: Any, y_pred: Any, 
                                   y_proba: Optional[Any] = None) -> bool:
        """
        Validate classification evaluation data.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Optional prediction probabilities
            
        Returns:
            True if data is valid
            
        Raises:
            ValidationError: If data is invalid
        """
        # Convert to numpy arrays
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        
        # Check shapes match
        if y_true.shape != y_pred.shape:
            raise ValidationError(
                f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
            )
        
        # Check for empty arrays
        if len(y_true) == 0:
            raise ValidationError("Empty arrays provided")
        
        # Check for missing values
        if np.any(pd.isna(y_true)):
            raise ValidationError("Missing values found in y_true")
        
        if np.any(pd.isna(y_pred)):
            raise ValidationError("Missing values found in y_pred")
        
        # Validate probabilities if provided
        if y_proba is not None:
            y_proba = np.asarray(y_proba)
            
            if len(y_proba) != len(y_true):
                raise ValidationError(
                    f"Probability array length {len(y_proba)} doesn't match labels {len(y_true)}"
                )
            
            # Check probability values are in valid range
            if np.any(y_proba < 0) or np.any(y_proba > 1):
                raise ValidationError("Probability values must be between 0 and 1")
        
        return True
    
    def validate_generative_data(self, references: Any, generated: Any) -> bool:
        """
        Validate generative AI evaluation data.
        
        Args:
            references: Reference texts
            generated: Generated texts
            
        Returns:
            True if data is valid
            
        Raises:
            ValidationError: If data is invalid
        """
        # Convert to lists if necessary
        if isinstance(references, str):
            references = [references]
        if isinstance(generated, str):
            generated = [generated]
        
        references = list(references)
        generated = list(generated)
        
        # Check lengths match
        if len(references) != len(generated):
            raise ValidationError(
                f"Length mismatch: {len(references)} references vs {len(generated)} generated texts"
            )
        
        # Check for empty lists
        if len(references) == 0:
            raise ValidationError("Empty text lists provided")
        
        # Check for None values
        if any(ref is None for ref in references):
            raise ValidationError("None values found in references")
        
        if any(gen is None for gen in generated):
            raise ValidationError("None values found in generated texts")
        
        # Check all items are strings
        if not all(isinstance(ref, str) for ref in references):
            raise ValidationError("All reference texts must be strings")
        
        if not all(isinstance(gen, str) for gen in generated):
            raise ValidationError("All generated texts must be strings")
        
        return True
    
    def validate_numeric_range(self, values: Any, min_val: float, max_val: float,
                             name: str = "values") -> bool:
        """
        Validate that numeric values are within a specified range.
        
        Args:
            values: Numeric values to validate
            min_val: Minimum allowed value
            max_val: Maximum allowed value
            name: Name of the values for error messages
            
        Returns:
            True if all values are in range
            
        Raises:
            ValidationError: If values are out of range
        """
        values = np.asarray(values)
        
        if not np.issubdtype(values.dtype, np.number):
            raise ValidationError(f"{name} must be numeric")
        
        if np.any(values < min_val):
            raise ValidationError(f"{name} contains values below minimum {min_val}")
        
        if np.any(values > max_val):
            raise ValidationError(f"{name} contains values above maximum {max_val}")
        
        return True
    
    def validate_configuration(self, config: Dict[str, Any], 
                             required_keys: List[str],
                             optional_keys: Optional[List[str]] = None) -> bool:
        """
        Validate configuration dictionary.
        
        Args:
            config: Configuration dictionary
            required_keys: List of required configuration keys
            optional_keys: List of optional configuration keys
            
        Returns:
            True if configuration is valid
            
        Raises:
            ValidationError: If configuration is invalid
        """
        if not isinstance(config, dict):
            raise ValidationError(f"Configuration must be a dictionary, got {type(config)}")
        
        # Check required keys
        missing_keys = [key for key in required_keys if key not in config]
        if missing_keys:
            raise ValidationError(f"Missing required configuration keys: {missing_keys}")
        
        # Check for unexpected keys if optional_keys is specified
        if optional_keys is not None:
            allowed_keys = set(required_keys + optional_keys)
            unexpected_keys = [key for key in config.keys() if key not in allowed_keys]
            if unexpected_keys:
                self.logger.warning(f"Unexpected configuration keys: {unexpected_keys}")
        
        return True
    
    def validate_metric_inputs(self, metric_name: str, **kwargs) -> bool:
        """
        Validate inputs for specific metrics.
        
        Args:
            metric_name: Name of the metric
            **kwargs: Metric input arguments
            
        Returns:
            True if inputs are valid
            
        Raises:
            ValidationError: If inputs are invalid
        """
        # Define required inputs for common metrics
        metric_requirements = {
            'accuracy': ['y_true', 'y_pred'],
            'precision': ['y_true', 'y_pred'],
            'recall': ['y_true', 'y_pred'],
            'f1_score': ['y_true', 'y_pred'],
            'roc_auc': ['y_true', 'y_proba'],
            'bleu': ['reference', 'candidate'],
            'rouge': ['reference', 'candidate'],
            'semantic_similarity': ['reference', 'candidate']
        }
        
        if metric_name not in metric_requirements:
            # Don't validate unknown metrics
            return True
        
        required_inputs = metric_requirements[metric_name]
        
        # Check required inputs are present
        missing_inputs = [inp for inp in required_inputs if inp not in kwargs]
        if missing_inputs:
            raise ValidationError(
                f"Missing required inputs for metric '{metric_name}': {missing_inputs}"
            )
        
        # Validate specific input combinations
        if metric_name in ['accuracy', 'precision', 'recall', 'f1_score']:
            self.validate_classification_data(
                kwargs['y_true'], 
                kwargs['y_pred'],
                kwargs.get('y_proba')
            )
        
        elif metric_name == 'roc_auc':
            self.validate_classification_data(
                kwargs['y_true'],
                kwargs.get('y_pred', kwargs['y_true']),  # y_pred might not be required for ROC AUC
                kwargs['y_proba']
            )
        
        elif metric_name in ['bleu', 'rouge', 'semantic_similarity']:
            self.validate_generative_data(
                [kwargs['reference']], 
                [kwargs['candidate']]
            )
        
        return True
    
    def validate_array_dimensions(self, arrays: List[np.ndarray], 
                                expected_shape: Optional[Tuple] = None,
                                same_shape: bool = True) -> bool:
        """
        Validate array dimensions.
        
        Args:
            arrays: List of arrays to validate
            expected_shape: Expected shape for all arrays
            same_shape: Whether all arrays should have the same shape
            
        Returns:
            True if arrays are valid
            
        Raises:
            ValidationError: If arrays have invalid dimensions
        """
        if not arrays:
            raise ValidationError("No arrays provided")
        
        arrays = [np.asarray(arr) for arr in arrays]
        
        # Check expected shape
        if expected_shape is not None:
            for i, arr in enumerate(arrays):
                if arr.shape != expected_shape:
                    raise ValidationError(
                        f"Array {i} has shape {arr.shape}, expected {expected_shape}"
                    )
        
        # Check same shape
        if same_shape and len(arrays) > 1:
            reference_shape = arrays[0].shape
            for i, arr in enumerate(arrays[1:], 1):
                if arr.shape != reference_shape:
                    raise ValidationError(
                        f"Array {i} has shape {arr.shape}, expected {reference_shape}"
                    )
        
        return True
    
    def validate_positive_number(self, value: Union[int, float], 
                               name: str = "value",
                               allow_zero: bool = False) -> bool:
        """
        Validate that a number is positive.
        
        Args:
            value: Number to validate
            name: Name for error messages
            allow_zero: Whether zero is allowed
            
        Returns:
            True if number is positive
            
        Raises:
            ValidationError: If number is not positive
        """
        if not isinstance(value, (int, float)):
            raise ValidationError(f"{name} must be a number, got {type(value)}")
        
        if np.isnan(value) or np.isinf(value):
            raise ValidationError(f"{name} must be a finite number")
        
        if allow_zero:
            if value < 0:
                raise ValidationError(f"{name} must be non-negative, got {value}")
        else:
            if value <= 0:
                raise ValidationError(f"{name} must be positive, got {value}")
        
        return True