"""
Metric Registry - Central registry for all available metrics
===========================================================
"""

from typing import Dict, List, Any, Callable, Optional, Union
import logging
from enum import Enum
import numpy as np


class MetricType(Enum):
    """Enumeration of metric types."""
    CLASSIFICATION = "classification"
    GENERATIVE = "generative"
    CUSTOM = "custom"
    REGRESSION = "regression"  # For future extension


class MetricCategory(Enum):
    """Enumeration of metric categories."""
    ACCURACY = "accuracy"
    PROBABILISTIC = "probabilistic"
    MULTICLASS = "multiclass"
    IMBALANCED = "imbalanced"
    TEXT_GENERATION = "text_generation"
    SEMANTIC = "semantic"
    DIVERSITY = "diversity"
    FLUENCY = "fluency"
    EFFICIENCY = "efficiency"
    CUSTOM = "custom"


class MetricInfo:
    """Information about a registered metric."""
    
    def __init__(self, name: str, metric_type: MetricType, category: MetricCategory,
                 description: str, compute_func: Callable, 
                 required_inputs: List[str], optional_inputs: List[str] = None):
        """
        Initialize metric information.
        
        Args:
            name: Metric name
            metric_type: Type of metric
            category: Category of metric
            description: Description of what the metric measures
            compute_func: Function to compute the metric
            required_inputs: List of required input parameter names
            optional_inputs: List of optional input parameter names
        """
        self.name = name
        self.metric_type = metric_type
        self.category = category
        self.description = description
        self.compute_func = compute_func
        self.required_inputs = required_inputs
        self.optional_inputs = optional_inputs or []
    
    def __str__(self) -> str:
        return f"{self.name} ({self.metric_type.value}/{self.category.value}): {self.description}"


class MetricRegistry:
    """
    Central registry for all available evaluation metrics.
    
    Manages registration, discovery, and computation of metrics across
    different evaluation types and domains.
    """
    
    def __init__(self):
        """Initialize metric registry."""
        self.metrics: Dict[str, MetricInfo] = {}
        self.logger = logging.getLogger(__name__)
        
        # Register built-in metrics
        self._register_builtin_metrics()
    
    def register_metric(self, metric_info: MetricInfo) -> None:
        """
        Register a metric in the registry.
        
        Args:
            metric_info: MetricInfo object containing metric details
        """
        if metric_info.name in self.metrics:
            self.logger.warning(f"Metric '{metric_info.name}' already registered. Overwriting.")
        
        self.metrics[metric_info.name] = metric_info
        self.logger.info(f"Registered metric: {metric_info.name}")
    
    def register_function_metric(self, name: str, metric_type: MetricType,
                                category: MetricCategory, description: str,
                                compute_func: Callable, required_inputs: List[str],
                                optional_inputs: List[str] = None) -> None:
        """
        Register a metric from a function.
        
        Args:
            name: Metric name
            metric_type: Type of metric
            category: Category of metric
            description: Description of the metric
            compute_func: Function to compute the metric
            required_inputs: Required input parameter names
            optional_inputs: Optional input parameter names
        """
        metric_info = MetricInfo(
            name=name,
            metric_type=metric_type,
            category=category,
            description=description,
            compute_func=compute_func,
            required_inputs=required_inputs,
            optional_inputs=optional_inputs
        )
        self.register_metric(metric_info)
    
    def get_metric(self, name: str) -> Optional[MetricInfo]:
        """
        Get metric information by name.
        
        Args:
            name: Metric name
            
        Returns:
            MetricInfo object or None if not found
        """
        return self.metrics.get(name)
    
    def get_metrics_by_type(self, metric_type: MetricType) -> List[MetricInfo]:
        """
        Get all metrics of a specific type.
        
        Args:
            metric_type: Type of metrics to retrieve
            
        Returns:
            List of MetricInfo objects
        """
        return [metric for metric in self.metrics.values() 
                if metric.metric_type == metric_type]
    
    def get_metrics_by_category(self, category: MetricCategory) -> List[MetricInfo]:
        """
        Get all metrics in a specific category.
        
        Args:
            category: Category of metrics to retrieve
            
        Returns:
            List of MetricInfo objects
        """
        return [metric for metric in self.metrics.values() 
                if metric.category == category]
    
    def list_metrics(self, metric_type: Optional[MetricType] = None,
                    category: Optional[MetricCategory] = None) -> List[str]:
        """
        List available metric names with optional filtering.
        
        Args:
            metric_type: Optional filter by metric type
            category: Optional filter by category
            
        Returns:
            List of metric names
        """
        metrics = self.metrics.values()
        
        if metric_type is not None:
            metrics = [m for m in metrics if m.metric_type == metric_type]
        
        if category is not None:
            metrics = [m for m in metrics if m.category == category]
        
        return [m.name for m in metrics]
    
    def compute_metric(self, name: str, **kwargs) -> Any:
        """
        Compute a specific metric.
        
        Args:
            name: Metric name
            **kwargs: Metric computation arguments
            
        Returns:
            Computed metric value(s)
        """
        if name not in self.metrics:
            raise ValueError(f"Metric '{name}' not found in registry")
        
        metric_info = self.metrics[name]
        
        # Validate required inputs
        missing_inputs = []
        for required_input in metric_info.required_inputs:
            if required_input not in kwargs:
                missing_inputs.append(required_input)
        
        if missing_inputs:
            raise ValueError(f"Missing required inputs for metric '{name}': {missing_inputs}")
        
        try:
            return metric_info.compute_func(**kwargs)
        except Exception as e:
            self.logger.error(f"Error computing metric '{name}': {e}")
            raise
    
    def compute_metrics(self, metric_names: List[str], **kwargs) -> Dict[str, Any]:
        """
        Compute multiple metrics.
        
        Args:
            metric_names: List of metric names to compute
            **kwargs: Metric computation arguments
            
        Returns:
            Dictionary mapping metric names to computed values
        """
        results = {}
        
        for name in metric_names:
            try:
                results[name] = self.compute_metric(name, **kwargs)
            except Exception as e:
                self.logger.warning(f"Failed to compute metric '{name}': {e}")
                results[name] = None
        
        return results
    
    def get_metric_info(self, name: str) -> str:
        """
        Get detailed information about a metric.
        
        Args:
            name: Metric name
            
        Returns:
            Formatted metric information string
        """
        if name not in self.metrics:
            return f"Metric '{name}' not found"
        
        metric = self.metrics[name]
        info = f"""
Metric: {metric.name}
Type: {metric.metric_type.value}
Category: {metric.category.value}
Description: {metric.description}
Required Inputs: {', '.join(metric.required_inputs)}
Optional Inputs: {', '.join(metric.optional_inputs)}
        """.strip()
        
        return info
    
    def remove_metric(self, name: str) -> None:
        """
        Remove a metric from the registry.
        
        Args:
            name: Metric name to remove
        """
        if name in self.metrics:
            del self.metrics[name]
            self.logger.info(f"Removed metric: {name}")
        else:
            self.logger.warning(f"Metric '{name}' not found for removal")
    
    def get_compatible_metrics(self, available_inputs: List[str],
                             metric_type: Optional[MetricType] = None) -> List[str]:
        """
        Get metrics that can be computed with available inputs.
        
        Args:
            available_inputs: List of available input parameter names
            metric_type: Optional filter by metric type
            
        Returns:
            List of compatible metric names
        """
        compatible = []
        
        for metric in self.metrics.values():
            if metric_type is not None and metric.metric_type != metric_type:
                continue
            
            # Check if all required inputs are available
            if all(req_input in available_inputs for req_input in metric.required_inputs):
                compatible.append(metric.name)
        
        return compatible
    
    def _register_builtin_metrics(self) -> None:
        """Register built-in metrics."""
        
        # Classification metrics
        self._register_classification_metrics()
        
        # Generative metrics
        self._register_generative_metrics()
    
    def _register_classification_metrics(self) -> None:
        """Register built-in classification metrics."""
        
        # Basic accuracy metrics
        self.register_function_metric(
            name="accuracy",
            metric_type=MetricType.CLASSIFICATION,
            category=MetricCategory.ACCURACY,
            description="Classification accuracy score",
            compute_func=lambda y_true, y_pred: np.mean(np.array(y_true) == np.array(y_pred)),
            required_inputs=["y_true", "y_pred"]
        )
        
        # Precision metrics
        self.register_function_metric(
            name="precision_macro",
            metric_type=MetricType.CLASSIFICATION,
            category=MetricCategory.ACCURACY,
            description="Macro-averaged precision score",
            compute_func=self._precision_macro,
            required_inputs=["y_true", "y_pred"]
        )
        
        # F1 metrics
        self.register_function_metric(
            name="f1_macro",
            metric_type=MetricType.CLASSIFICATION,
            category=MetricCategory.ACCURACY,
            description="Macro-averaged F1 score",
            compute_func=self._f1_macro,
            required_inputs=["y_true", "y_pred"]
        )
        
        # Probabilistic metrics
        self.register_function_metric(
            name="roc_auc",
            metric_type=MetricType.CLASSIFICATION,
            category=MetricCategory.PROBABILISTIC,
            description="ROC AUC score",
            compute_func=self._roc_auc,
            required_inputs=["y_true", "y_proba"]
        )
    
    def _register_generative_metrics(self) -> None:
        """Register built-in generative metrics."""
        
        # BLEU metrics
        self.register_function_metric(
            name="bleu_1",
            metric_type=MetricType.GENERATIVE,
            category=MetricCategory.TEXT_GENERATION,
            description="BLEU-1 score",
            compute_func=self._bleu_1,
            required_inputs=["reference", "candidate"]
        )
        
        # Semantic similarity
        self.register_function_metric(
            name="semantic_similarity",
            metric_type=MetricType.GENERATIVE,
            category=MetricCategory.SEMANTIC,
            description="Semantic similarity between texts",
            compute_func=self._semantic_similarity,
            required_inputs=["reference", "candidate"],
            optional_inputs=["embeddings_ref", "embeddings_cand"]
        )
        
        # Diversity metrics
        self.register_function_metric(
            name="distinct_1",
            metric_type=MetricType.GENERATIVE,
            category=MetricCategory.DIVERSITY,
            description="Distinct unigram ratio",
            compute_func=self._distinct_1,
            required_inputs=["texts"]
        )
    
    # Metric computation helper functions
    def _precision_macro(self, y_true, y_pred):
        """Compute macro-averaged precision."""
        from sklearn.metrics import precision_score
        import numpy as np
        return precision_score(np.array(y_true), np.array(y_pred), average='macro', zero_division=0)
    
    def _f1_macro(self, y_true, y_pred):
        """Compute macro-averaged F1 score."""
        from sklearn.metrics import f1_score
        import numpy as np
        return f1_score(np.array(y_true), np.array(y_pred), average='macro', zero_division=0)
    
    def _roc_auc(self, y_true, y_proba):
        """Compute ROC AUC score."""
        from sklearn.metrics import roc_auc_score
        import numpy as np
        return roc_auc_score(np.array(y_true), np.array(y_proba))
    
    def _bleu_1(self, reference, candidate):
        """Compute BLEU-1 score."""
        from .generative_metrics import GenerativeMetrics
        gm = GenerativeMetrics()
        bleu_scores = gm.calculate_bleu_score(reference, candidate, max_n=1)
        return bleu_scores.get('bleu_1', 0.0)
    
    def _semantic_similarity(self, reference, candidate, embeddings_ref=None, embeddings_cand=None):
        """Compute semantic similarity."""
        from .generative_metrics import GenerativeMetrics
        gm = GenerativeMetrics()
        return gm.calculate_semantic_similarity(reference, candidate, embeddings_ref, embeddings_cand)
    
    def _distinct_1(self, texts):
        """Compute distinct-1 ratio."""
        from .generative_metrics import GenerativeMetrics
        gm = GenerativeMetrics()
        diversity = gm.calculate_diversity_metrics(texts)
        return diversity.get('distinct_1', 0.0)


# Global metric registry instance
_global_registry = None


def get_global_registry() -> MetricRegistry:
    """Get the global metric registry instance."""
    global _global_registry
    if _global_registry is None:
        _global_registry = MetricRegistry()
    return _global_registry


def register_metric(metric_info: MetricInfo) -> None:
    """Register a metric in the global registry."""
    get_global_registry().register_metric(metric_info)


def compute_metric(name: str, **kwargs) -> Any:
    """Compute a metric using the global registry."""
    return get_global_registry().compute_metric(name, **kwargs)