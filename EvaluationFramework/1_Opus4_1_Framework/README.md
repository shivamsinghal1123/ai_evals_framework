# AI Evaluation Framework

A comprehensive, modular framework for evaluating both classification and generative AI models with extensive metrics, visualization capabilities, and production-ready features.

## 🚀 Quick Start

### Installation

1. **Clone or download the framework**
2. **Install dependencies:**
   ```bash
   python setup.py --install-deps
   ```

3. **Verify installation:**
   ```bash
   python setup.py --run-examples
   ```

### Basic Usage

```python
from src.evaluators.classification_evaluator import ClassificationEvaluator
import pandas as pd

# Load your evaluation data
data = pd.read_csv('your_data.csv')

# Create and run evaluator
evaluator = ClassificationEvaluator()
evaluator.load_data(data)
metrics = evaluator.compute_metrics()

# Generate report
report = evaluator.generate_report()
print(report)
```

## 📁 Project Structure

```
EvaluationFramework/1_Opus4_1_Framework/
├── src/
│   ├── core/                 # Core framework components
│   │   ├── base_evaluator.py     # Abstract base evaluator
│   │   ├── config_manager.py     # Configuration management
│   │   └── data_loader.py        # Data loading utilities
│   ├── evaluators/           # Model evaluators
│   │   ├── classification_evaluator.py
│   │   ├── generative_evaluator.py
│   │   └── custom_metrics.py
│   ├── metrics/              # Metrics computation
│   │   ├── classification_metrics.py
│   │   ├── generative_metrics.py
│   │   └── metric_registry.py
│   ├── utils/                # Utility modules
│   │   ├── visualization.py
│   │   ├── logger.py
│   │   └── validators.py
│   └── output/               # Output handlers
│       ├── console_reporter.py
│       └── csv_exporter.py
├── configs/                  # Configuration files
│   ├── classification_config.yaml
│   ├── generative_config.yaml
│   └── custom_config.yaml
├── examples/                 # Usage examples and sample data
│   ├── usage_examples.py
│   ├── sample_classification_data.csv
│   └── sample_generative_data.csv
├── main.py                   # Main entry point
├── requirements.txt          # Dependencies
└── setup.py                 # Setup script
```

## 🔧 Features

### Classification Evaluation
- **Comprehensive Metrics:** Accuracy, Precision, Recall, F1-Score, AUC-ROC, AUC-PR
- **Advanced Analysis:** Confusion Matrix, Classification Report, Per-class Metrics
- **Statistical Tests:** McNemar's Test, Cohen's Kappa, Matthews Correlation Coefficient
- **Visualization:** ROC Curves, Precision-Recall Curves, Confusion Matrix Heatmaps

### Generative Model Evaluation
- **Text Quality Metrics:** BLEU, ROUGE (1, 2, L), METEOR
- **Semantic Similarity:** Cosine Similarity, Semantic Textual Similarity
- **Diversity Metrics:** Distinct-n, Self-BLEU, Entropy
- **Length Analysis:** Length Distribution, Compression Ratio

### Framework Features
- **Modular Architecture:** Easy to extend and customize
- **Configuration Management:** YAML/JSON configuration with validation
- **Multiple Output Formats:** Console, CSV, JSON, HTML reports
- **Visualization:** Built-in plotting and charting capabilities
- **Logging:** Comprehensive logging with configurable levels
- **Data Validation:** Input validation and error handling
- **Extensibility:** Plugin system for custom metrics

## 📊 Supported Metrics

### Classification Metrics
| Category | Metrics |
|----------|---------|
| **Basic** | Accuracy, Precision, Recall, F1-Score |
| **Probabilistic** | AUC-ROC, AUC-PR, Log Loss, Brier Score |
| **Multi-class** | Macro/Micro/Weighted averages |
| **Statistical** | Cohen's Kappa, Matthews Correlation, McNemar's Test |
| **Threshold** | Optimal threshold selection, Precision-Recall trade-offs |

### Generative Metrics
| Category | Metrics |
|----------|---------|
| **N-gram Based** | BLEU (1-4), ROUGE (1, 2, L), METEOR |
| **Semantic** | Cosine Similarity, STS Scores |
| **Diversity** | Distinct-n, Self-BLEU, Entropy |
| **Quality** | Length Analysis, Fluency Scores |

## 🛠️ Configuration

### YAML Configuration Example

```yaml
evaluation:
  name: "My Classification Evaluation"
  type: "classification"
  
data:
  file_path: "data/my_data.csv"
  target_column: "y_true"
  prediction_column: "y_pred"
  probability_columns: ["prob_0", "prob_1", "prob_2"]

metrics:
  include:
    - "accuracy"
    - "f1_score"
    - "roc_auc"
    - "precision_recall_curve"
  
output:
  formats: ["console", "csv", "json"]
  save_path: "outputs/"
  include_plots: true

visualization:
  figsize: [10, 8]
  dpi: 300
  style: "seaborn"
```

## 💻 Usage Examples

### 1. Classification Evaluation

```python
from src.evaluators.classification_evaluator import ClassificationEvaluator
import pandas as pd

# Load data
data = pd.read_csv('examples/sample_classification_data.csv')

# Create evaluator
evaluator = ClassificationEvaluator()
evaluator.load_data(data)

# Compute metrics
metrics = evaluator.compute_metrics()

# Display results
evaluator.display_results()

# Export to CSV
evaluator.export_results('outputs/classification_results.csv')
```

### 2. Generative Model Evaluation

```python
from src.evaluators.generative_evaluator import GenerativeEvaluator
import pandas as pd

# Load data with reference and prediction columns
data = pd.read_csv('examples/sample_generative_data.csv')

# Create evaluator
evaluator = GenerativeEvaluator()
evaluator.load_data(data)

# Compute metrics
metrics = evaluator.compute_metrics()

# Generate comprehensive report
report = evaluator.generate_report()
print(report)
```

### 3. Custom Configuration

```python
from src.core.config_manager import ConfigManager
from src.evaluators.classification_evaluator import ClassificationEvaluator

# Load custom configuration
config_manager = ConfigManager()
config = config_manager.load_config('configs/custom_config.yaml')

# Create evaluator with config
evaluator = ClassificationEvaluator(config=config)
```

### 4. Custom Metrics

```python
from src.evaluators.custom_metrics import CustomMetrics
import numpy as np

# Define custom metric
def my_custom_metric(y_true, y_pred):
    return np.mean(y_true == y_pred) * 100

# Register custom metric
custom_metrics = CustomMetrics()
custom_metrics.register_metric('custom_accuracy', my_custom_metric)

# Use in evaluation
evaluator = ClassificationEvaluator(custom_metrics=custom_metrics)
```

## 🎨 Visualization

The framework provides rich visualization capabilities:

### Classification Visualizations
- **ROC Curves:** Multi-class ROC curves with AUC values
- **Precision-Recall Curves:** Per-class PR curves
- **Confusion Matrix:** Interactive heatmaps
- **Feature Importance:** Various importance plots
- **Calibration Plots:** Reliability diagrams

### Generative Visualizations
- **Length Distribution:** Histogram of generated text lengths
- **Score Distribution:** Distribution of quality metrics
- **Comparison Plots:** Side-by-side metric comparisons

```python
from src.utils.visualization import Visualizer

# Create visualizer
viz = Visualizer()

# Plot ROC curves
viz.plot_roc_curve(y_true, y_proba, class_names=['A', 'B', 'C'])

# Plot confusion matrix
viz.plot_confusion_matrix(y_true, y_pred, class_names=['A', 'B', 'C'])

# Save plots
viz.save_plot('outputs/roc_curves.png')
```

## 📈 Output Formats

### Console Output
```
Classification Evaluation Report
===============================
Dataset: sample_data.csv
Evaluation Date: 2024-01-15 10:30:00

Accuracy: 0.8500
F1 Score (macro): 0.8234
Precision (macro): 0.8456
Recall (macro): 0.8123

Per-class Metrics:
Class 0 - Precision: 0.90, Recall: 0.85, F1: 0.87
Class 1 - Precision: 0.82, Recall: 0.88, F1: 0.85
Class 2 - Precision: 0.83, Recall: 0.75, F1: 0.79
```

### CSV Export
Detailed metrics exported to CSV for further analysis:
- Per-class metrics
- Confusion matrix
- Probability distributions
- Performance statistics

### JSON Export
Structured data export for programmatic access:
```json
{
  "evaluation_info": {
    "timestamp": "2024-01-15T10:30:00",
    "dataset": "sample_data.csv",
    "evaluator": "ClassificationEvaluator"
  },
  "metrics": {
    "accuracy": 0.8500,
    "f1_macro": 0.8234,
    "precision_macro": 0.8456,
    "recall_macro": 0.8123
  }
}
```

## 🔌 Extensibility

### Adding Custom Evaluators

```python
from src.core.base_evaluator import BaseEvaluator

class MyCustomEvaluator(BaseEvaluator):
    def validate_data(self):
        # Custom validation logic
        pass
    
    def compute_metrics(self):
        # Custom metrics computation
        return metrics_dict
    
    def generate_report(self):
        # Custom report generation
        return report_string
```

### Custom Metrics Registration

```python
from src.metrics.metric_registry import MetricRegistry

# Register new metric
registry = MetricRegistry()
registry.register('my_metric', my_metric_function, 'Custom Metric Description')

# Use in evaluations
metrics = registry.compute_all(y_true, y_pred)
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=src/

# Run specific test
python -m pytest tests/test_classification_evaluator.py
```

## 📚 Dependencies

- **Core:** `pandas`, `numpy`, `scikit-learn`
- **Visualization:** `matplotlib`, `seaborn`
- **NLP:** `nltk`, `rouge-score`
- **Configuration:** `pyyaml`
- **Optional:** `sentence-transformers` (for semantic similarity)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Troubleshooting

### Common Issues

**Import Errors:**
```bash
# Ensure all dependencies are installed
python setup.py --install-deps
```

**NLTK Data Missing:**
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

**Configuration Errors:**
- Verify YAML syntax in config files
- Check file paths are absolute or relative to working directory
- Ensure required columns exist in data files

### Getting Help

1. Check the examples in `examples/usage_examples.py`
2. Review configuration templates in `configs/`
3. Run setup verification: `python setup.py --run-examples`
4. Check the logs in the `logs/` directory

## 🔮 Roadmap

- [ ] Support for regression evaluation metrics
- [ ] Integration with MLflow for experiment tracking
- [ ] Web-based dashboard for interactive evaluation
- [ ] Support for distributed evaluation
- [ ] Model explanation and interpretability features
- [ ] Automated hyperparameter tuning integration
- [ ] Real-time evaluation streaming capabilities