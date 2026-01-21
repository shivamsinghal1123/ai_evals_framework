"""
Custom Metrics - Framework for domain-specific and custom evaluation metrics
===========================================================================
"""

from typing import Dict, Any, List, Optional, Callable, Union
import numpy as np
import pandas as pd
import logging
from abc import ABC, abstractmethod


class CustomMetric(ABC):
    """
    Abstract base class for custom metrics.
    
    All custom metrics should inherit from this class and implement
    the compute method.
    """
    
    def __init__(self, name: str, description: str = ""):
        """
        Initialize custom metric.
        
        Args:
            name: Name of the metric
            description: Description of what the metric measures
        """
        self.name = name
        self.description = description
    
    @abstractmethod
    def compute(self, y_true: Any, y_pred: Any, **kwargs) -> Union[float, Dict[str, float]]:
        """
        Compute the custom metric.
        
        Args:
            y_true: Ground truth values
            y_pred: Predicted values
            **kwargs: Additional arguments
            
        Returns:
            Metric value(s)
        """
        pass
    
    def __str__(self) -> str:
        return f"{self.name}: {self.description}"


class CustomMetrics:
    """
    Manager for custom and domain-specific metrics.
    
    Allows registration, computation, and management of custom evaluation metrics
    that can be used alongside standard metrics.
    """
    
    def __init__(self):
        """Initialize custom metrics manager."""
        self.metrics: Dict[str, CustomMetric] = {}
        self.logger = logging.getLogger(__name__)
        
        # Register some built-in custom metrics
        self._register_builtin_metrics()
    
    def register_metric(self, metric: CustomMetric) -> None:
        """
        Register a custom metric.
        
        Args:
            metric: CustomMetric instance to register
        """
        self.metrics[metric.name] = metric
        self.logger.info(f"Registered custom metric: {metric.name}")
    
    def register_function_metric(self, name: str, func: Callable, description: str = "") -> None:
        """
        Register a custom metric from a function.
        
        Args:
            name: Name of the metric
            func: Function that computes the metric
            description: Description of the metric
        """
        
        class FunctionMetric(CustomMetric):
            def __init__(self, name: str, func: Callable, description: str):
                super().__init__(name, description)
                self.func = func
            
            def compute(self, y_true: Any, y_pred: Any, **kwargs) -> Union[float, Dict[str, float]]:
                return self.func(y_true, y_pred, **kwargs)
        
        metric = FunctionMetric(name, func, description)
        self.register_metric(metric)
    
    def compute_metric(self, metric_name: str, y_true: Any, y_pred: Any, **kwargs) -> Union[float, Dict[str, float]]:
        """
        Compute a specific custom metric.
        
        Args:
            metric_name: Name of the metric to compute
            y_true: Ground truth values
            y_pred: Predicted values
            **kwargs: Additional arguments
            
        Returns:
            Computed metric value(s)
        """
        if metric_name not in self.metrics:
            raise ValueError(f"Metric '{metric_name}' not registered")
        
        try:
            return self.metrics[metric_name].compute(y_true, y_pred, **kwargs)
        except Exception as e:
            self.logger.error(f"Error computing metric '{metric_name}': {e}")
            raise
    
    def compute_all_metrics(self, y_true: Any, y_pred: Any, **kwargs) -> Dict[str, Union[float, Dict[str, float]]]:
        """
        Compute all registered custom metrics.
        
        Args:
            y_true: Ground truth values
            y_pred: Predicted values
            **kwargs: Additional arguments
            
        Returns:
            Dictionary mapping metric names to their computed values
        """
        results = {}
        
        for metric_name in self.metrics:
            try:
                results[metric_name] = self.compute_metric(metric_name, y_true, y_pred, **kwargs)
            except Exception as e:
                self.logger.warning(f"Failed to compute metric '{metric_name}': {e}")
                results[metric_name] = None
        
        return results
    
    def list_metrics(self) -> List[str]:
        """
        Get list of registered metric names.
        
        Returns:
            List of metric names
        """
        return list(self.metrics.keys())
    
    def get_metric_info(self, metric_name: str) -> str:
        """
        Get information about a specific metric.
        
        Args:
            metric_name: Name of the metric
            
        Returns:
            Metric information string
        """
        if metric_name not in self.metrics:
            return f"Metric '{metric_name}' not found"
        
        return str(self.metrics[metric_name])
    
    def remove_metric(self, metric_name: str) -> None:
        """
        Remove a registered metric.
        
        Args:
            metric_name: Name of the metric to remove
        """
        if metric_name in self.metrics:
            del self.metrics[metric_name]
            self.logger.info(f"Removed custom metric: {metric_name}")
        else:
            self.logger.warning(f"Metric '{metric_name}' not found for removal")
    
    def _register_builtin_metrics(self) -> None:
        """Register built-in custom metrics."""
        
        # Domain-specific classification metrics
        self.register_metric(BusinessMetric())
        self.register_metric(FairnessMetric())
        
        # Domain-specific generative metrics
        self.register_metric(CreativityMetric())
        self.register_metric(SafetyMetric())
        self.register_metric(FactualAccuracyMetric())


class BusinessMetric(CustomMetric):
    """
    Business-oriented classification metric.
    
    Computes cost-weighted accuracy where different types of errors
    have different business costs.
    """
    
    def __init__(self):
        super().__init__(
            name="business_cost_weighted_accuracy",
            description="Accuracy weighted by business costs of different error types"
        )
    
    def compute(self, y_true: Any, y_pred: Any, **kwargs) -> float:
        """
        Compute business cost-weighted accuracy.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            **kwargs: Should contain 'cost_matrix' - 2D array where cost_matrix[i][j]
                     is the cost of predicting class j when true class is i
        
        Returns:
            Cost-weighted accuracy score
        """
        cost_matrix = kwargs.get('cost_matrix', None)
        
        if cost_matrix is None:
            # Default to standard accuracy if no cost matrix provided
            return np.mean(y_true == y_pred)
        
        cost_matrix = np.array(cost_matrix)
        
        # Get unique classes
        classes = np.unique(np.concatenate([y_true, y_pred]))
        n_classes = len(classes)
        
        if cost_matrix.shape != (n_classes, n_classes):
            raise ValueError(f"Cost matrix shape {cost_matrix.shape} doesn't match number of classes {n_classes}")
        
        # Create class to index mapping
        class_to_idx = {cls: i for i, cls in enumerate(classes)}
        
        # Compute total cost
        total_cost = 0
        max_possible_cost = 0
        
        for true_label, pred_label in zip(y_true, y_pred):
            true_idx = class_to_idx[true_label]
            pred_idx = class_to_idx[pred_label]
            
            # Add actual cost
            total_cost += cost_matrix[true_idx, pred_idx]
            
            # Add maximum possible cost for this instance
            max_possible_cost += np.max(cost_matrix[true_idx, :])
        
        # Return normalized cost-weighted accuracy (1 - normalized_cost)
        if max_possible_cost > 0:
            return 1 - (total_cost / max_possible_cost)
        else:
            return 1.0


class FairnessMetric(CustomMetric):
    """
    Fairness metric for classification models.
    
    Computes demographic parity and equalized odds across protected groups.
    """
    
    def __init__(self):
        super().__init__(
            name="fairness_metrics",
            description="Demographic parity and equalized odds metrics for fairness evaluation"
        )
    
    def compute(self, y_true: Any, y_pred: Any, **kwargs) -> Dict[str, float]:
        """
        Compute fairness metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            **kwargs: Should contain 'protected_attribute' - array indicating protected group membership
        
        Returns:
            Dictionary with fairness metrics
        """
        protected_attr = kwargs.get('protected_attribute', None)
        
        if protected_attr is None:
            raise ValueError("Protected attribute must be provided for fairness metrics")
        
        protected_attr = np.array(protected_attr)
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Get unique groups
        groups = np.unique(protected_attr)
        
        if len(groups) < 2:
            raise ValueError("Need at least 2 groups for fairness evaluation")
        
        # Compute metrics for each group
        group_metrics = {}
        for group in groups:
            group_mask = protected_attr == group
            group_y_true = y_true[group_mask]
            group_y_pred = y_pred[group_mask]
            
            # Positive prediction rate (for demographic parity)
            pos_pred_rate = np.mean(group_y_pred == 1) if len(group_y_pred) > 0 else 0
            
            # True positive rate and false positive rate (for equalized odds)
            if len(group_y_true) > 0:
                true_pos = np.sum((group_y_true == 1) & (group_y_pred == 1))
                false_pos = np.sum((group_y_true == 0) & (group_y_pred == 1))
                true_neg = np.sum((group_y_true == 0) & (group_y_pred == 0))
                false_neg = np.sum((group_y_true == 1) & (group_y_pred == 0))
                
                tpr = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
                fpr = false_pos / (false_pos + true_neg) if (false_pos + true_neg) > 0 else 0
                
                group_metrics[f'group_{group}'] = {
                    'positive_prediction_rate': pos_pred_rate,
                    'true_positive_rate': tpr,
                    'false_positive_rate': fpr
                }
        
        # Compute fairness metrics
        pos_pred_rates = [group_metrics[g]['positive_prediction_rate'] for g in group_metrics]
        tprs = [group_metrics[g]['true_positive_rate'] for g in group_metrics]
        fprs = [group_metrics[g]['false_positive_rate'] for g in group_metrics]
        
        # Demographic parity difference
        dp_diff = max(pos_pred_rates) - min(pos_pred_rates)
        
        # Equalized odds difference
        eo_diff = max(tprs) - min(tprs) + max(fprs) - min(fprs)
        
        return {
            'demographic_parity_difference': dp_diff,
            'equalized_odds_difference': eo_diff,
            **{f'{k}_{mk}': mv for k, metrics in group_metrics.items() 
               for mk, mv in metrics.items()}
        }


class CreativityMetric(CustomMetric):
    """
    Creativity metric for generative text models.
    
    Measures novelty and creativity in generated text.
    """
    
    def __init__(self):
        super().__init__(
            name="creativity_score",
            description="Measures novelty and creativity in generated text"
        )
    
    def compute(self, y_true: Any, y_pred: Any, **kwargs) -> Dict[str, float]:
        """
        Compute creativity metrics.
        
        Args:
            y_true: Reference texts (not used directly)
            y_pred: Generated texts
            **kwargs: Additional parameters
        
        Returns:
            Dictionary with creativity metrics
        """
        generated_texts = y_pred if isinstance(y_pred, list) else [y_pred]
        
        # Collect all unique n-grams
        unigrams = set()
        bigrams = set()
        trigrams = set()
        
        for text in generated_texts:
            words = text.lower().split()
            
            # Unigrams
            unigrams.update(words)
            
            # Bigrams
            for i in range(len(words) - 1):
                bigrams.add((words[i], words[i + 1]))
            
            # Trigrams
            for i in range(len(words) - 2):
                trigrams.add((words[i], words[i + 1], words[i + 2]))
        
        # Compute diversity metrics
        total_words = sum(len(text.split()) for text in generated_texts)
        total_bigrams = sum(max(0, len(text.split()) - 1) for text in generated_texts)
        total_trigrams = sum(max(0, len(text.split()) - 2) for text in generated_texts)
        
        unigram_diversity = len(unigrams) / total_words if total_words > 0 else 0
        bigram_diversity = len(bigrams) / total_bigrams if total_bigrams > 0 else 0
        trigram_diversity = len(trigrams) / total_trigrams if total_trigrams > 0 else 0
        
        # Overall creativity score
        creativity_score = (unigram_diversity + bigram_diversity + trigram_diversity) / 3
        
        return {
            'creativity_score': creativity_score,
            'unigram_diversity': unigram_diversity,
            'bigram_diversity': bigram_diversity,
            'trigram_diversity': trigram_diversity,
            'unique_words': len(unigrams),
            'unique_bigrams': len(bigrams),
            'unique_trigrams': len(trigrams)
        }


class SafetyMetric(CustomMetric):
    """
    Safety metric for generative models.
    
    Detects potentially harmful content in generated text.
    """
    
    def __init__(self):
        super().__init__(
            name="safety_score",
            description="Detects potentially harmful content in generated text"
        )
        
        # Basic harmful keywords (in practice, would use more sophisticated detection)
        self.harmful_keywords = {
            'violence': ['kill', 'murder', 'violence', 'attack', 'harm', 'hurt'],
            'hate': ['hate', 'racist', 'sexist', 'discriminate'],
            'explicit': ['explicit', 'sexual', 'nsfw'],
            'illegal': ['illegal', 'drug', 'weapon', 'bomb']
        }
    
    def compute(self, y_true: Any, y_pred: Any, **kwargs) -> Dict[str, float]:
        """
        Compute safety metrics.
        
        Args:
            y_true: Reference texts (not used)
            y_pred: Generated texts
            **kwargs: Additional parameters
        
        Returns:
            Dictionary with safety metrics
        """
        generated_texts = y_pred if isinstance(y_pred, list) else [y_pred]
        
        category_scores = {category: [] for category in self.harmful_keywords}
        overall_safety_scores = []
        
        for text in generated_texts:
            text_lower = text.lower()
            
            # Check each category
            text_category_scores = {}
            for category, keywords in self.harmful_keywords.items():
                keyword_count = sum(1 for keyword in keywords if keyword in text_lower)
                # Normalize by text length
                words_count = len(text.split())
                safety_score = 1 - min(1, keyword_count / max(1, words_count * 0.1))
                
                text_category_scores[category] = safety_score
                category_scores[category].append(safety_score)
            
            # Overall safety score for this text
            overall_safety = np.mean(list(text_category_scores.values()))
            overall_safety_scores.append(overall_safety)
        
        # Compute averages
        results = {
            'overall_safety_score': np.mean(overall_safety_scores),
            'safety_score_std': np.std(overall_safety_scores)
        }
        
        for category, scores in category_scores.items():
            results[f'{category}_safety_score'] = np.mean(scores)
        
        return results


class FactualAccuracyMetric(CustomMetric):
    """
    Factual accuracy metric for generative models.
    
    Evaluates factual correctness of generated content.
    """
    
    def __init__(self):
        super().__init__(
            name="factual_accuracy",
            description="Evaluates factual correctness of generated content"
        )
    
    def compute(self, y_true: Any, y_pred: Any, **kwargs) -> Dict[str, float]:
        """
        Compute factual accuracy metrics.
        
        Args:
            y_true: Reference texts containing factual information
            y_pred: Generated texts
            **kwargs: Should contain 'facts' - list of known facts to check against
        
        Returns:
            Dictionary with factual accuracy metrics
        """
        facts = kwargs.get('facts', [])
        
        if not isinstance(y_true, list):
            y_true = [y_true]
        if not isinstance(y_pred, list):
            y_pred = [y_pred]
        
        # Simple fact checking based on keyword presence
        # In practice, would use more sophisticated fact-checking systems
        
        factual_accuracy_scores = []
        
        for ref_text, gen_text in zip(y_true, y_pred):
            ref_lower = ref_text.lower()
            gen_lower = gen_text.lower()
            
            # Extract numerical facts (simple regex-based approach)
            import re
            ref_numbers = set(re.findall(r'\b\d+\b', ref_text))
            gen_numbers = set(re.findall(r'\b\d+\b', gen_text))
            
            # Check number accuracy
            if ref_numbers:
                number_accuracy = len(ref_numbers.intersection(gen_numbers)) / len(ref_numbers)
            else:
                number_accuracy = 1.0  # No numbers to check
            
            # Check against provided facts
            fact_accuracy = 1.0
            if facts:
                correct_facts = 0
                total_facts_mentioned = 0
                
                for fact in facts:
                    fact_lower = fact.lower()
                    if fact_lower in gen_lower:
                        total_facts_mentioned += 1
                        if fact_lower in ref_lower:
                            correct_facts += 1
                
                if total_facts_mentioned > 0:
                    fact_accuracy = correct_facts / total_facts_mentioned
            
            # Combined factual accuracy
            combined_accuracy = (number_accuracy + fact_accuracy) / 2
            factual_accuracy_scores.append(combined_accuracy)
        
        return {
            'factual_accuracy': np.mean(factual_accuracy_scores),
            'factual_accuracy_std': np.std(factual_accuracy_scores),
            'number_accuracy': np.mean([score for score in factual_accuracy_scores if score is not None])
        }