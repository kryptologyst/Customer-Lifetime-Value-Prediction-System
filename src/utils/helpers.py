"""
Utility functions for Customer Lifetime Value prediction system.

This module contains common utility functions used across the CLV prediction system.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import yaml
import json
import pickle
from datetime import datetime
import warnings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_random_seeds(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    # Note: Additional framework seeds would be set here if using PyTorch, TensorFlow, etc.


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load configuration from {config_path}: {e}")
        raise


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration file
    """
    try:
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        logger.info(f"Saved configuration to {config_path}")
    except Exception as e:
        logger.error(f"Failed to save configuration to {config_path}: {e}")
        raise


def create_directory_structure(base_path: str) -> None:
    """
    Create standard directory structure for the project.
    
    Args:
        base_path: Base path for the project
    """
    directories = [
        "data/raw",
        "data/processed", 
        "data/external",
        "models",
        "logs",
        "outputs",
        "assets",
        "checkpoints"
    ]
    
    base_path = Path(base_path)
    
    for directory in directories:
        dir_path = base_path / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {dir_path}")


def save_model(model: Any, model_path: str) -> None:
    """
    Save trained model to file.
    
    Args:
        model: Trained model object
        model_path: Path to save model file
    """
    try:
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Saved model to {model_path}")
    except Exception as e:
        logger.error(f"Failed to save model to {model_path}: {e}")
        raise


def load_model(model_path: str) -> Any:
    """
    Load trained model from file.
    
    Args:
        model_path: Path to model file
        
    Returns:
        Loaded model object
    """
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        logger.info(f"Loaded model from {model_path}")
        return model
    except Exception as e:
        logger.error(f"Failed to load model from {model_path}: {e}")
        raise


def calculate_business_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate business-relevant metrics for CLV prediction.
    
    Args:
        y_true: True CLV values
        y_pred: Predicted CLV values
        
    Returns:
        Dictionary of business metrics
    """
    metrics = {}
    
    # Revenue concentration
    total_revenue = np.sum(y_true)
    top_20_pct_revenue = np.sum(np.sort(y_true.values)[::-1][:int(len(y_true) * 0.2)])
    metrics['revenue_concentration'] = top_20_pct_revenue / total_revenue if total_revenue > 0 else 0
    
    # High-value customer accuracy
    high_value_threshold = np.percentile(y_true, 80)
    high_value_mask = y_true >= high_value_threshold
    if np.any(high_value_mask):
        from sklearn.metrics import mean_absolute_error
        metrics['high_value_customer_mae'] = mean_absolute_error(
            y_true[high_value_mask], 
            y_pred[high_value_mask]
        )
    else:
        metrics['high_value_customer_mae'] = 0
    
    # Customer value distribution
    metrics['predicted_value_std'] = np.std(y_pred)
    metrics['actual_value_std'] = np.std(y_true)
    
    return metrics


def format_currency(amount: float, currency: str = "USD") -> str:
    """
    Format amount as currency string.
    
    Args:
        amount: Amount to format
        currency: Currency code
        
    Returns:
        Formatted currency string
    """
    if currency == "USD":
        return f"${amount:,.2f}"
    else:
        return f"{amount:,.2f} {currency}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """
    Format value as percentage string.
    
    Args:
        value: Value to format (as decimal)
        decimals: Number of decimal places
        
    Returns:
        Formatted percentage string
    """
    return f"{value * 100:.{decimals}f}%"


def validate_data_quality(df: pd.DataFrame, required_columns: List[str]) -> Dict[str, Any]:
    """
    Validate data quality for CLV prediction.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required columns
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'is_valid': True,
        'issues': [],
        'warnings': [],
        'stats': {}
    }
    
    # Check required columns
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        validation_results['is_valid'] = False
        validation_results['issues'].append(f"Missing required columns: {missing_columns}")
    
    # Check for empty DataFrame
    if len(df) == 0:
        validation_results['is_valid'] = False
        validation_results['issues'].append("DataFrame is empty")
    
    # Check for duplicate rows
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        validation_results['warnings'].append(f"Found {duplicates} duplicate rows")
    
    # Check for missing values
    missing_values = df.isnull().sum()
    columns_with_missing = missing_values[missing_values > 0]
    if len(columns_with_missing) > 0:
        validation_results['warnings'].append(f"Missing values in columns: {columns_with_missing.to_dict()}")
    
    # Basic statistics
    validation_results['stats'] = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'duplicate_rows': duplicates,
        'missing_values': missing_values.sum()
    }
    
    return validation_results


def generate_model_report(model_name: str, evaluation_results: Dict[str, Any], 
                        feature_importance: Optional[pd.DataFrame] = None) -> str:
    """
    Generate a comprehensive model report.
    
    Args:
        model_name: Name of the model
        evaluation_results: Model evaluation results
        feature_importance: Feature importance DataFrame
        
    Returns:
        Formatted model report string
    """
    report = f"# Model Report: {model_name}\n\n"
    
    # Performance metrics
    report += "## Performance Metrics\n\n"
    ml_metrics = evaluation_results.get('ml_metrics', {})
    for metric, value in ml_metrics.items():
        if isinstance(value, float):
            report += f"- **{metric.upper()}**: {value:.3f}\n"
        else:
            report += f"- **{metric.upper()}**: {value}\n"
    
    # Business metrics
    report += "\n## Business Metrics\n\n"
    business_metrics = evaluation_results.get('business_metrics', {})
    for metric, value in business_metrics.items():
        if isinstance(value, float):
            report += f"- **{metric.replace('_', ' ').title()}**: {value:.3f}\n"
        else:
            report += f"- **{metric.replace('_', ' ').title()}**: {value}\n"
    
    # Feature importance
    if feature_importance is not None:
        report += "\n## Feature Importance\n\n"
        report += "Top 10 most important features:\n\n"
        top_features = feature_importance.head(10)
        for _, row in top_features.iterrows():
            report += f"- **{row['feature']}**: {row['importance']:.3f}\n"
    
    # Cross-validation scores
    cv_scores = evaluation_results.get('cv_scores', {})
    if cv_scores:
        report += "\n## Cross-Validation Scores\n\n"
        for metric, value in cv_scores.items():
            if isinstance(value, float):
                report += f"- **{metric.replace('_', ' ').title()}**: {value:.3f}\n"
            else:
                report += f"- **{metric.replace('_', ' ').title()}**: {value}\n"
    
    return report


def log_experiment(experiment_name: str, config: Dict[str, Any], 
                  results: Dict[str, Any], log_dir: str = "logs") -> None:
    """
    Log experiment details and results.
    
    Args:
        experiment_name: Name of the experiment
        config: Experiment configuration
        results: Experiment results
        log_dir: Directory to save logs
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{experiment_name}_{timestamp}.json"
    
    experiment_log = {
        'experiment_name': experiment_name,
        'timestamp': timestamp,
        'config': config,
        'results': results
    }
    
    try:
        with open(log_file, 'w') as f:
            json.dump(experiment_log, f, indent=2, default=str)
        logger.info(f"Logged experiment to {log_file}")
    except Exception as e:
        logger.error(f"Failed to log experiment: {e}")


def suppress_warnings():
    """Suppress common warnings for cleaner output."""
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning)
    warnings.filterwarnings('ignore', category=DeprecationWarning)


def get_system_info() -> Dict[str, str]:
    """
    Get system information for reproducibility.
    
    Returns:
        Dictionary with system information
    """
    import platform
    import sys
    
    return {
        'python_version': sys.version,
        'platform': platform.platform(),
        'architecture': platform.architecture()[0],
        'processor': platform.processor(),
        'numpy_version': np.__version__,
        'pandas_version': pd.__version__
    }


def main():
    """Main function for testing utilities."""
    logger.info("Testing utility functions...")
    
    # Test random seed setting
    set_random_seeds(42)
    logger.info("Random seeds set successfully")
    
    # Test directory creation
    create_directory_structure("test_output")
    logger.info("Directory structure created")
    
    # Test system info
    system_info = get_system_info()
    logger.info(f"System info: {system_info}")
    
    # Test data validation
    test_df = pd.DataFrame({
        'feature1': [1, 2, 3, 4, 5],
        'feature2': [10, 20, 30, 40, 50],
        'target': [100, 200, 300, 400, 500]
    })
    
    validation_results = validate_data_quality(test_df, ['feature1', 'feature2', 'target'])
    logger.info(f"Validation results: {validation_results}")
    
    logger.info("Utility functions tested successfully!")


if __name__ == "__main__":
    main()
