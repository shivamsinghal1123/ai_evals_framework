"""
Logger - Logging utility configuration
======================================
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Union
from datetime import datetime


class Logger:
    """
    Centralized logging configuration for the evaluation framework.
    
    Provides standardized logging setup with file and console handlers,
    configurable log levels, and formatted output.
    """
    
    def __init__(self):
        """Initialize logger configuration."""
        self._loggers = {}
    
    def setup_logger(self, name: str, 
                    level: Union[str, int] = logging.INFO,
                    log_file: Optional[Union[str, Path]] = None,
                    console_output: bool = True,
                    file_mode: str = 'a') -> logging.Logger:
        """
        Setup and configure a logger.
        
        Args:
            name: Logger name
            level: Logging level
            log_file: Optional log file path
            console_output: Whether to output to console
            file_mode: File mode for log file ('a' for append, 'w' for write)
            
        Returns:
            Configured logger instance
        """
        # Check if logger already exists
        if name in self._loggers:
            return self._loggers[name]
        
        # Create logger
        logger = logging.getLogger(name)
        logger.setLevel(level)
        
        # Clear existing handlers to avoid duplicates
        logger.handlers.clear()
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        simple_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
        
        # Console handler
        if console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(level)
            console_handler.setFormatter(simple_formatter)
            logger.addHandler(console_handler)
        
        # File handler
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(log_path, mode=file_mode)
            file_handler.setLevel(level)
            file_handler.setFormatter(detailed_formatter)
            logger.addHandler(file_handler)
        
        # Store logger reference
        self._loggers[name] = logger
        
        return logger
    
    def get_logger(self, name: str) -> logging.Logger:
        """
        Get existing logger or create a basic one.
        
        Args:
            name: Logger name
            
        Returns:
            Logger instance
        """
        if name in self._loggers:
            return self._loggers[name]
        else:
            return self.setup_logger(name)
    
    def set_log_level(self, name: str, level: Union[str, int]) -> None:
        """
        Set log level for existing logger.
        
        Args:
            name: Logger name
            level: New log level
        """
        if name in self._loggers:
            logger = self._loggers[name]
            logger.setLevel(level)
            
            # Update handler levels too
            for handler in logger.handlers:
                handler.setLevel(level)
    
    def create_evaluation_logger(self, evaluation_id: str,
                                log_dir: Optional[Union[str, Path]] = None) -> logging.Logger:
        """
        Create a logger specifically for evaluation runs.
        
        Args:
            evaluation_id: Unique evaluation identifier
            log_dir: Directory for log files
            
        Returns:
            Configured evaluation logger
        """
        logger_name = f"evaluation_{evaluation_id}"
        
        if log_dir:
            log_file = Path(log_dir) / f"evaluation_{evaluation_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        else:
            log_file = None
        
        return self.setup_logger(
            name=logger_name,
            level=logging.INFO,
            log_file=log_file,
            console_output=True
        )
    
    def disable_logging(self, name: str) -> None:
        """
        Disable logging for a specific logger.
        
        Args:
            name: Logger name
        """
        if name in self._loggers:
            self._loggers[name].disabled = True
    
    def enable_logging(self, name: str) -> None:
        """
        Enable logging for a specific logger.
        
        Args:
            name: Logger name
        """
        if name in self._loggers:
            self._loggers[name].disabled = False
    
    @staticmethod
    def setup_framework_logging(log_level: str = "INFO",
                              log_file: Optional[str] = None) -> None:
        """
        Setup logging for the entire evaluation framework.
        
        Args:
            log_level: Default log level
            log_file: Optional log file path
        """
        # Convert string level to logging constant
        level_map = {
            'DEBUG': logging.DEBUG,
            'INFO': logging.INFO,
            'WARNING': logging.WARNING,
            'ERROR': logging.ERROR,
            'CRITICAL': logging.CRITICAL
        }
        
        numeric_level = level_map.get(log_level.upper(), logging.INFO)
        
        # Configure root logger
        logging.basicConfig(
            level=numeric_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[
                logging.StreamHandler(sys.stdout),
                *([] if not log_file else [logging.FileHandler(log_file)])
            ]
        )
        
        # Suppress noisy third-party loggers
        logging.getLogger('matplotlib').setLevel(logging.WARNING)
        logging.getLogger('PIL').setLevel(logging.WARNING)
        logging.getLogger('urllib3').setLevel(logging.WARNING)


# Global logger instance
_global_logger_manager = None


def get_logger_manager() -> Logger:
    """Get the global logger manager instance."""
    global _global_logger_manager
    if _global_logger_manager is None:
        _global_logger_manager = Logger()
    return _global_logger_manager


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance using the global manager."""
    return get_logger_manager().get_logger(name)