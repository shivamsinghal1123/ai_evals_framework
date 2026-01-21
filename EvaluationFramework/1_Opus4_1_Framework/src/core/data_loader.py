"""
Data Loader - Handle various data input formats and validation
=============================================================
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Union, List, Optional
from pathlib import Path
import logging
import json
import yaml


class DataLoader:
    """
    Handles loading and preprocessing of evaluation data from various formats.
    
    Supports CSV, JSON, Excel, Parquet, and other common data formats.
    Provides data validation and preprocessing capabilities.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize data loader.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        self.supported_formats = ['.csv', '.json', '.xlsx', '.xls', '.parquet', '.pkl']
    
    def load_data(self, filepath: Union[str, Path], **kwargs) -> pd.DataFrame:
        """
        Load data from file with automatic format detection.
        
        Args:
            filepath: Path to data file
            **kwargs: Additional arguments passed to pandas reader
            
        Returns:
            Loaded data as DataFrame
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")
        
        if filepath.suffix.lower() not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")
        
        try:
            if filepath.suffix.lower() == '.csv':
                return self._load_csv(filepath, **kwargs)
            elif filepath.suffix.lower() == '.json':
                return self._load_json(filepath, **kwargs)
            elif filepath.suffix.lower() in ['.xlsx', '.xls']:
                return self._load_excel(filepath, **kwargs)
            elif filepath.suffix.lower() == '.parquet':
                return self._load_parquet(filepath, **kwargs)
            elif filepath.suffix.lower() == '.pkl':
                return self._load_pickle(filepath, **kwargs)
            else:
                raise ValueError(f"Format not implemented: {filepath.suffix}")
                
        except Exception as e:
            self.logger.error(f"Error loading data from {filepath}: {e}")
            raise
    
    def _load_csv(self, filepath: Path, **kwargs) -> pd.DataFrame:
        """Load CSV file."""
        default_args = {
            'encoding': 'utf-8',
            'na_values': ['', 'NA', 'N/A', 'null', 'NULL', 'None']
        }
        default_args.update(kwargs)
        
        df = pd.read_csv(filepath, **default_args)
        self.logger.info(f"Loaded CSV: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def _load_json(self, filepath: Path, **kwargs) -> pd.DataFrame:
        """Load JSON file."""
        default_args = {'orient': 'records'}
        default_args.update(kwargs)
        
        df = pd.read_json(filepath, **default_args)
        self.logger.info(f"Loaded JSON: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def _load_excel(self, filepath: Path, **kwargs) -> pd.DataFrame:
        """Load Excel file."""
        default_args = {'sheet_name': 0}
        default_args.update(kwargs)
        
        df = pd.read_excel(filepath, **default_args)
        self.logger.info(f"Loaded Excel: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def _load_parquet(self, filepath: Path, **kwargs) -> pd.DataFrame:
        """Load Parquet file."""
        df = pd.read_parquet(filepath, **kwargs)
        self.logger.info(f"Loaded Parquet: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def _load_pickle(self, filepath: Path, **kwargs) -> pd.DataFrame:
        """Load Pickle file."""
        df = pd.read_pickle(filepath, **kwargs)
        self.logger.info(f"Loaded Pickle: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def validate_classification_data(self, df: pd.DataFrame, 
                                   true_col: str = 'y_true', 
                                   pred_col: str = 'y_pred',
                                   prob_cols: Optional[List[str]] = None) -> bool:
        """
        Validate classification data format.
        
        Args:
            df: DataFrame to validate
            true_col: Column name for true labels
            pred_col: Column name for predicted labels
            prob_cols: Column names for prediction probabilities
            
        Returns:
            True if data is valid
        """
        try:
            # Check required columns exist
            if true_col not in df.columns:
                raise ValueError(f"True labels column '{true_col}' not found")
            
            if pred_col not in df.columns:
                raise ValueError(f"Predicted labels column '{pred_col}' not found")
            
            # Check for missing values in required columns
            if df[true_col].isnull().any():
                raise ValueError(f"Missing values found in '{true_col}' column")
            
            if df[pred_col].isnull().any():
                raise ValueError(f"Missing values found in '{pred_col}' column")
            
            # Validate probability columns if provided
            if prob_cols:
                for col in prob_cols:
                    if col not in df.columns:
                        raise ValueError(f"Probability column '{col}' not found")
                    
                    if not pd.api.types.is_numeric_dtype(df[col]):
                        raise ValueError(f"Probability column '{col}' must be numeric")
                    
                    if (df[col] < 0).any() or (df[col] > 1).any():
                        raise ValueError(f"Probability column '{col}' values must be between 0 and 1")
            
            # Check if labels are consistent
            unique_true = set(df[true_col].unique())
            unique_pred = set(df[pred_col].unique())
            
            if not unique_pred.issubset(unique_true):
                extra_preds = unique_pred - unique_true
                self.logger.warning(f"Predicted labels contain classes not in true labels: {extra_preds}")
            
            self.logger.info("Classification data validation passed")
            return True
            
        except Exception as e:
            self.logger.error(f"Classification data validation failed: {e}")
            return False
    
    def validate_generative_data(self, df: pd.DataFrame,
                               reference_col: str = 'reference',
                               generated_col: str = 'generated') -> bool:
        """
        Validate generative AI evaluation data format.
        
        Args:
            df: DataFrame to validate
            reference_col: Column name for reference text
            generated_col: Column name for generated text
            
        Returns:
            True if data is valid
        """
        try:
            # Check required columns exist
            if reference_col not in df.columns:
                raise ValueError(f"Reference text column '{reference_col}' not found")
            
            if generated_col not in df.columns:
                raise ValueError(f"Generated text column '{generated_col}' not found")
            
            # Check for missing values
            if df[reference_col].isnull().any():
                raise ValueError(f"Missing values found in '{reference_col}' column")
            
            if df[generated_col].isnull().any():
                raise ValueError(f"Missing values found in '{generated_col}' column")
            
            # Check data types
            if not pd.api.types.is_string_dtype(df[reference_col]):
                df[reference_col] = df[reference_col].astype(str)
                self.logger.warning(f"Converted '{reference_col}' to string type")
            
            if not pd.api.types.is_string_dtype(df[generated_col]):
                df[generated_col] = df[generated_col].astype(str)
                self.logger.warning(f"Converted '{generated_col}' to string type")
            
            # Check for empty strings
            empty_ref = (df[reference_col].str.strip() == '').sum()
            empty_gen = (df[generated_col].str.strip() == '').sum()
            
            if empty_ref > 0:
                self.logger.warning(f"Found {empty_ref} empty reference texts")
            
            if empty_gen > 0:
                self.logger.warning(f"Found {empty_gen} empty generated texts")
            
            self.logger.info("Generative data validation passed")
            return True
            
        except Exception as e:
            self.logger.error(f"Generative data validation failed: {e}")
            return False
    
    def preprocess_data(self, df: pd.DataFrame, 
                       preprocessing_config: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """
        Apply preprocessing steps to the data.
        
        Args:
            df: DataFrame to preprocess
            preprocessing_config: Configuration for preprocessing steps
            
        Returns:
            Preprocessed DataFrame
        """
        if not preprocessing_config:
            return df
        
        df_processed = df.copy()
        
        # Handle missing values
        if 'handle_missing' in preprocessing_config:
            missing_config = preprocessing_config['handle_missing']
            strategy = missing_config.get('strategy', 'drop')
            
            if strategy == 'drop':
                df_processed = df_processed.dropna()
            elif strategy == 'fill':
                fill_value = missing_config.get('fill_value', '')
                df_processed = df_processed.fillna(fill_value)
        
        # Remove duplicates
        if preprocessing_config.get('remove_duplicates', False):
            original_len = len(df_processed)
            df_processed = df_processed.drop_duplicates()
            removed = original_len - len(df_processed)
            if removed > 0:
                self.logger.info(f"Removed {removed} duplicate rows")
        
        # Text preprocessing for generative data
        if 'text_preprocessing' in preprocessing_config:
            text_config = preprocessing_config['text_preprocessing']
            text_columns = text_config.get('columns', [])
            
            for col in text_columns:
                if col in df_processed.columns:
                    if text_config.get('lowercase', False):
                        df_processed[col] = df_processed[col].str.lower()
                    
                    if text_config.get('strip_whitespace', True):
                        df_processed[col] = df_processed[col].str.strip()
                    
                    if text_config.get('remove_extra_spaces', True):
                        df_processed[col] = df_processed[col].str.replace(r'\s+', ' ', regex=True)
        
        self.logger.info(f"Data preprocessing completed: {len(df_processed)} rows remaining")
        return df_processed
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics for the data.
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary containing summary statistics
        """
        summary = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'memory_usage': df.memory_usage(deep=True).sum()
        }
        
        # Add numeric column statistics
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            summary['numeric_stats'] = df[numeric_cols].describe().to_dict()
        
        # Add categorical column statistics
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) > 0:
            summary['categorical_stats'] = {}
            for col in categorical_cols:
                summary['categorical_stats'][col] = {
                    'unique_count': df[col].nunique(),
                    'most_frequent': df[col].mode().iloc[0] if not df[col].mode().empty else None
                }
        
        return summary