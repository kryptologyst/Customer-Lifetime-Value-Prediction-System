# Customer Lifetime Value Prediction System

A comprehensive, production-ready system for predicting Customer Lifetime Value (CLV) using advanced machine learning techniques and business analytics.

## ⚠️ IMPORTANT DISCLAIMER

**This is an experimental research and educational tool.**

- This application is for research and educational purposes only
- Do not use predictions for automated business decisions without human review
- All predictions should be validated by domain experts
- This tool does not provide financial or business advice
- Use at your own risk and responsibility

## Overview

This system implements state-of-the-art Customer Lifetime Value prediction models with comprehensive evaluation, explainability, and business analytics. It's designed for Growth & Customer Experience (CX) use cases including customer segmentation, CLV prediction, churn analysis, and marketing optimization.

### Key Features

- **Multiple Advanced Models**: Linear Regression, Gradient Boosting, XGBoost, LightGBM, BG/NBD + Gamma-Gamma
- **Comprehensive Evaluation**: ML metrics, business KPIs, Gini coefficient, lift analysis
- **Explainability**: SHAP explanations, feature importance, uncertainty quantification
- **Interactive Demo**: Streamlit application for model exploration and analysis
- **Production Ready**: Type hints, comprehensive testing, configuration management
- **Business Analytics**: Customer segmentation, RFM analysis, revenue forecasting

## Quick Start

### Prerequisites

- Python 3.10 or higher
- pip or conda package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Customer-Lifetime-Value-Prediction-System.git
cd Customer-Lifetime-Value-Prediction-System
```

2. Install dependencies:
```bash
pip install -e .
```

3. Run the interactive demo:
```bash
streamlit run demo/app.py
```

4. Train models:
```bash
python scripts/train.py --generate-data --save-models
```

## Dataset Schema

### Canonical Input Files

#### transactions.csv
```csv
transaction_id,customer_id,timestamp,amount,quantity,product_id,store_id
1,1001,2023-01-15 10:30:00,29.99,1,101,1
2,1001,2023-01-20 14:15:00,49.99,2,102,1
```

#### customers.csv
```csv
customer_id,cohort_date,channel,region,age_group,income_segment
1001,2023-01-01,organic,North,26-35,medium
1002,2023-01-02,paid,South,36-45,high
```

#### catalog.csv
```csv
product_id,product_name,category,subcategory,cost,margin
101,Product A,Electronics,Premium,20.00,0.33
102,Product B,Clothing,Standard,30.00,0.40
```

### Synthetic Data Generation

The system can generate realistic synthetic data for testing and demonstration:

```python
from src.data.pipeline import CLVDataPipeline

pipeline = CLVDataPipeline()
data = pipeline.generate_synthetic_data()
```

## Models

### Supported Models

1. **Linear Regression**: Baseline model with RFM features
2. **Gradient Boosting**: Ensemble method with feature importance
3. **XGBoost**: Advanced gradient boosting with regularization
4. **LightGBM**: Fast gradient boosting with categorical support
5. **BG/NBD + Gamma-Gamma**: Probabilistic model for purchase frequency and monetary value

### Model Training

```python
from src.models.clv_models import create_model

# Create and train a model
model = create_model('xgboost', {'n_estimators': 100})
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

### Ensemble Models

```python
from src.models.clv_models import CLVModelEnsemble

# Create ensemble of multiple models
ensemble = CLVModelEnsemble([model1, model2, model3])
ensemble.fit(X_train, y_train)
predictions = ensemble.predict(X_test)
```

## Evaluation Metrics

### Machine Learning Metrics

- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Square Error
- **R²**: Coefficient of Determination
- **MAPE**: Mean Absolute Percentage Error
- **SMAPE**: Symmetric Mean Absolute Percentage Error

### Business Metrics

- **Gini Coefficient**: Model discrimination power
- **Lift at Percentiles**: Performance at different customer segments
- **Revenue Concentration**: High-value customer identification
- **Calibration Error**: Prediction reliability

### Model Comparison

```python
from src.eval.evaluator import CLVEvaluator

evaluator = CLVEvaluator({'cv_folds': 5})
evaluation = evaluator.evaluate_model(model, X_train, y_train, X_test, y_test, 'Model Name')

# Create leaderboard
leaderboard = evaluator.create_leaderboard()
```

## Explainability

### SHAP Explanations

```python
from src.eval.explainer import CLVExplainer

explainer = CLVExplainer({})
explanations = explainer.explain_model(model, X_train, y_train, X_test, 'Model Name')

# Generate SHAP plots
explainer.plot_shap_summary('Model Name')
explainer.plot_feature_importance('Model Name')
```

### Feature Importance Analysis

- Model-specific feature importance
- Permutation importance
- SHAP value analysis
- Feature interaction analysis

### Uncertainty Quantification

- Prediction intervals (90%, 95%)
- Bootstrap uncertainty estimation
- Cross-validation confidence bounds
- Calibration analysis

## Interactive Demo

The Streamlit application provides an interactive interface for:

- **Data Overview**: Data exploration and visualization
- **Model Training**: Train and compare multiple models
- **Predictions**: Individual customer and segment predictions
- **Analysis**: Model performance and explainability analysis

### Running the Demo

```bash
streamlit run demo/app.py
```

### Demo Features

1. **Data Generation**: Generate synthetic customer data
2. **Model Training**: Train multiple CLV models
3. **Performance Comparison**: Interactive model comparison
4. **Individual Predictions**: Predict CLV for specific customers
5. **Segment Analysis**: Analyze customer segments
6. **Model Explanations**: SHAP and feature importance analysis

## Configuration

### Configuration File (configs/config.yaml)

```yaml
# Data configuration
data:
  synthetic:
    n_customers: 10000
    n_transactions_per_customer: 50
    start_date: "2020-01-01"
    end_date: "2023-12-31"
    seed: 42

# Model configuration
model:
  xgboost:
    n_estimators: 100
    max_depth: 6
    learning_rate: 0.1
    subsample: 0.8

# Evaluation configuration
evaluation:
  comprehensive:
    test_size: 0.2
    validation_size: 0.2
    cv_folds: 5
    metrics:
      - mae
      - rmse
      - mape
      - smape
      - r2
      - gini_coefficient
      - lift_at_percentile
```

## Testing

### Run Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_clv_system.py
```

### Test Coverage

- Unit tests for all components
- Integration tests for complete pipeline
- Model validation tests
- Data pipeline tests
- Evaluation and explainability tests

## 📁 Project Structure

```
clv-prediction/
├── src/                          # Source code
│   ├── data/                     # Data pipeline
│   │   └── pipeline.py           # CLV data pipeline
│   ├── models/                   # Model implementations
│   │   └── clv_models.py        # CLV prediction models
│   ├── eval/                     # Evaluation and explainability
│   │   ├── evaluator.py         # Model evaluation
│   │   └── explainer.py         # Model explainability
│   └── utils/                    # Utility functions
├── configs/                      # Configuration files
│   └── config.yaml              # Main configuration
├── scripts/                      # Training and utility scripts
│   └── train.py                 # Main training script
├── tests/                        # Test suite
│   └── test_clv_system.py       # Comprehensive tests
├── demo/                         # Streamlit demo
│   └── app.py                   # Demo application
├── data/                         # Data directory
│   ├── raw/                     # Raw data files
│   ├── processed/               # Processed data files
│   └── external/                # External data files
├── assets/                       # Generated assets
├── logs/                         # Log files
├── outputs/                      # Training outputs
├── pyproject.toml               # Project configuration
├── .gitignore                   # Git ignore file
└── README.md                    # This file
```

## 🔧 Development

### Code Quality

The project uses modern Python development practices:

- **Type Hints**: Full type annotation coverage
- **Documentation**: Google/NumPy docstring format
- **Code Formatting**: Black and Ruff for code quality
- **Testing**: Comprehensive test suite with pytest
- **Configuration**: YAML-based configuration management

### Pre-commit Hooks

```bash
# Install pre-commit hooks
pre-commit install

# Run manually
pre-commit run --all-files
```

### Adding New Models

1. Create model class inheriting from `CLVModel`
2. Implement `fit()` and `predict()` methods
3. Add to model factory in `clv_models.py`
4. Add tests in `test_clv_system.py`
5. Update configuration schema

## 📊 Business Use Cases

### Customer Segmentation

- **High Value Customers**: Identify customers with highest CLV potential
- **At-Risk Customers**: Detect customers likely to churn
- **Growth Opportunities**: Find customers with growth potential

### Marketing Optimization

- **Acquisition Strategy**: Optimize customer acquisition costs
- **Retention Programs**: Target retention efforts effectively
- **Upselling/Cross-selling**: Identify opportunities for additional sales

### Revenue Forecasting

- **Customer Revenue**: Predict future customer revenue
- **Cohort Analysis**: Analyze customer cohorts over time
- **Business Planning**: Support strategic business decisions

## Limitations and Considerations

### Model Limitations

- **Data Quality**: Model performance depends on data quality
- **Temporal Changes**: Customer behavior may change over time
- **External Factors**: Economic conditions, competition, etc.
- **Model Assumptions**: Each model makes specific assumptions

### Business Considerations

- **Human Review**: Always validate predictions with domain experts
- **Regular Retraining**: Models should be retrained periodically
- **A/B Testing**: Validate model impact through controlled experiments
- **Ethical Use**: Ensure fair and ethical use of predictions

### Technical Limitations

- **Computational Resources**: Some models require significant computational power
- **Data Privacy**: Ensure compliance with data privacy regulations
- **Model Interpretability**: Complex models may be less interpretable
- **Scalability**: Consider scalability for large datasets

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## References

- Fader, P. S., Hardie, B. G., & Lee, K. L. (2005). "Counting your customers" the easy way: An alternative to the Pareto/NBD model
- Gupta, S., Hanssens, D., Hardie, B., Kahn, W., Kumar, V., Lin, N., ... & Zhang, J. (2006). Modeling customer lifetime value
- Kumar, V., & Reinartz, W. (2016). Creating enduring customer value
- Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions

## Support

For questions, issues, or contributions, please:

1. Check the documentation and examples
2. Search existing issues
3. Create a new issue with detailed description
4. Provide reproducible examples

---

**Remember**: This tool is for research and educational purposes only. Always validate predictions with domain experts and do not use for automated business decisions without human review.
# Customer-Lifetime-Value-Prediction-System
