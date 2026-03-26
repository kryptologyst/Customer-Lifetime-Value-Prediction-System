"""
Evaluation module for Customer Lifetime Value prediction.

This module provides comprehensive evaluation metrics, business KPIs,
and model comparison capabilities for CLV prediction models.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
from omegaconf import OmegaConf

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CLVEvaluator:
    """
    Comprehensive evaluator for CLV prediction models.
    
    Provides both ML metrics and business KPIs for model evaluation.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the evaluator.
        
        Args:
            config: Evaluation configuration
        """
        self.config = config
        self.results = {}
        
    def evaluate_model(self, model, X_train: pd.DataFrame, y_train: pd.Series,
                      X_test: pd.DataFrame, y_test: pd.Series,
                      model_name: str) -> Dict[str, Any]:
        """
        Evaluate a single model comprehensively.
        
        Args:
            model: Trained CLV model
            X_train: Training features
            y_train: Training targets
            X_test: Test features
            y_test: Test targets
            model_name: Name of the model
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Make predictions
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        
        # Calculate ML metrics
        ml_metrics = self._calculate_ml_metrics(y_test, test_pred)
        
        # Calculate business metrics
        business_metrics = self._calculate_business_metrics(y_test, test_pred)
        
        # Calculate advanced metrics
        advanced_metrics = self._calculate_advanced_metrics(y_test, test_pred)
        
        # Cross-validation scores
        cv_scores = self._calculate_cv_scores(model, X_train, y_train)
        
        # Combine all metrics
        evaluation_results = {
            'model_name': model_name,
            'ml_metrics': ml_metrics,
            'business_metrics': business_metrics,
            'advanced_metrics': advanced_metrics,
            'cv_scores': cv_scores,
            'predictions': {
                'train': train_pred,
                'test': test_pred
            }
        }
        
        self.results[model_name] = evaluation_results
        return evaluation_results
    
    def _calculate_ml_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate standard ML metrics."""
        return {
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2': r2_score(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred) * 100,
            'smape': self._calculate_smape(y_true, y_pred),
            'max_error': np.max(np.abs(y_true - y_pred)),
            'mean_error': np.mean(y_true - y_pred)
        }
    
    def _calculate_smape(self, y_true: pd.Series, y_pred: np.ndarray) -> float:
        """Calculate Symmetric Mean Absolute Percentage Error."""
        return np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100
    
    def _calculate_business_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate business-relevant metrics."""
        # Gini coefficient for model discrimination
        gini_coefficient = self._calculate_gini_coefficient(y_true, y_pred)
        
        # Lift metrics
        lift_metrics = self._calculate_lift_metrics(y_true, y_pred)
        
        # Revenue impact metrics
        revenue_metrics = self._calculate_revenue_metrics(y_true, y_pred)
        
        return {
            'gini_coefficient': gini_coefficient,
            **lift_metrics,
            **revenue_metrics
        }
    
    def _calculate_gini_coefficient(self, y_true: pd.Series, y_pred: np.ndarray) -> float:
        """Calculate Gini coefficient for model discrimination."""
        # Sort by predicted values
        sorted_indices = np.argsort(y_pred)[::-1]
        sorted_true = y_true.iloc[sorted_indices].values
        
        # Calculate cumulative sums
        n = len(sorted_true)
        cumsum_true = np.cumsum(sorted_true)
        cumsum_perfect = np.cumsum(np.sort(y_true.values)[::-1])
        
        # Calculate Gini coefficient
        gini = (2 * np.sum(cumsum_true) - n * cumsum_true[-1]) / (n * cumsum_true[-1])
        perfect_gini = (2 * np.sum(cumsum_perfect) - n * cumsum_perfect[-1]) / (n * cumsum_perfect[-1])
        
        return gini / perfect_gini if perfect_gini > 0 else 0
    
    def _calculate_lift_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate lift metrics at different percentiles."""
        # Sort by predicted values
        sorted_indices = np.argsort(y_pred)[::-1]
        sorted_true = y_true.iloc[sorted_indices].values
        
        n = len(sorted_true)
        lift_metrics = {}
        
        for percentile in [10, 20, 30, 50]:
            top_n = int(n * percentile / 100)
            if top_n > 0:
                top_true = sorted_true[:top_n]
                overall_mean = np.mean(sorted_true)
                lift = np.mean(top_true) / overall_mean if overall_mean > 0 else 0
                lift_metrics[f'lift_at_{percentile}pct'] = lift
        
        return lift_metrics
    
    def _calculate_revenue_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate revenue impact metrics."""
        # Revenue concentration
        total_revenue = np.sum(y_true)
        top_20_pct_revenue = np.sum(np.sort(y_true.values)[::-1][:int(len(y_true) * 0.2)])
        revenue_concentration = top_20_pct_revenue / total_revenue if total_revenue > 0 else 0
        
        # Prediction accuracy for high-value customers
        high_value_threshold = np.percentile(y_true, 80)
        high_value_mask = y_true >= high_value_threshold
        high_value_mae = mean_absolute_error(
            y_true[high_value_mask], 
            y_pred[high_value_mask]
        ) if np.any(high_value_mask) else 0
        
        return {
            'revenue_concentration': revenue_concentration,
            'high_value_customer_mae': high_value_mae
        }
    
    def _calculate_advanced_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate advanced evaluation metrics."""
        # Prediction intervals
        residuals = y_true - y_pred
        prediction_interval_90 = np.percentile(np.abs(residuals), 90)
        prediction_interval_95 = np.percentile(np.abs(residuals), 95)
        
        # Calibration metrics
        calibration_error = self._calculate_calibration_error(y_true, y_pred)
        
        return {
            'prediction_interval_90': prediction_interval_90,
            'prediction_interval_95': prediction_interval_95,
            'calibration_error': calibration_error,
            'residual_std': np.std(residuals)
        }
    
    def _calculate_calibration_error(self, y_true: pd.Series, y_pred: np.ndarray) -> float:
        """Calculate calibration error for regression."""
        # Bin predictions and calculate calibration error
        n_bins = 10
        bin_boundaries = np.linspace(y_pred.min(), y_pred.max(), n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        calibration_error = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_pred >= bin_lower) & (y_pred < bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = np.abs(y_true[in_bin] - y_pred[in_bin]).mean()
                avg_confidence_in_bin = np.mean(y_pred[in_bin])
                calibration_error += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return calibration_error
    
    def _calculate_cv_scores(self, model, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Calculate cross-validation scores."""
        cv_folds = self.config.get('cv_folds', 5)
        
        # Calculate CV scores for different metrics
        cv_scores = {}
        
        # MAE CV scores
        mae_scores = cross_val_score(model.model, X, y, cv=cv_folds, 
                                   scoring='neg_mean_absolute_error')
        cv_scores['mae_cv_mean'] = -mae_scores.mean()
        cv_scores['mae_cv_std'] = mae_scores.std()
        
        # R² CV scores
        r2_scores = cross_val_score(model.model, X, y, cv=cv_folds, scoring='r2')
        cv_scores['r2_cv_mean'] = r2_scores.mean()
        cv_scores['r2_cv_std'] = r2_scores.std()
        
        return cv_scores
    
    def create_leaderboard(self) -> pd.DataFrame:
        """
        Create a model leaderboard with all evaluation metrics.
        
        Returns:
            DataFrame with model rankings and metrics
        """
        if not self.results:
            raise ValueError("No evaluation results available. Run evaluate_model first.")
        
        leaderboard_data = []
        
        for model_name, results in self.results.items():
            row = {
                'model': model_name,
                'mae': results['ml_metrics']['mae'],
                'rmse': results['ml_metrics']['rmse'],
                'r2': results['ml_metrics']['r2'],
                'mape': results['ml_metrics']['mape'],
                'smape': results['ml_metrics']['smape'],
                'gini_coefficient': results['business_metrics']['gini_coefficient'],
                'lift_at_20pct': results['business_metrics'].get('lift_at_20pct', 0),
                'revenue_concentration': results['business_metrics']['revenue_concentration'],
                'calibration_error': results['advanced_metrics']['calibration_error'],
                'mae_cv_mean': results['cv_scores']['mae_cv_mean'],
                'r2_cv_mean': results['cv_scores']['r2_cv_mean']
            }
            leaderboard_data.append(row)
        
        leaderboard = pd.DataFrame(leaderboard_data)
        
        # Add rankings
        leaderboard['mae_rank'] = leaderboard['mae'].rank()
        leaderboard['r2_rank'] = leaderboard['r2'].rank(ascending=False)
        leaderboard['gini_rank'] = leaderboard['gini_coefficient'].rank(ascending=False)
        
        # Overall rank (average of key metrics)
        leaderboard['overall_rank'] = (
            leaderboard['mae_rank'] + 
            leaderboard['r2_rank'] + 
            leaderboard['gini_rank']
        ) / 3
        
        return leaderboard.sort_values('overall_rank')
    
    def plot_model_comparison(self, save_path: Optional[str] = None) -> None:
        """
        Create visualization comparing model performance.
        
        Args:
            save_path: Optional path to save the plot
        """
        if not self.results:
            raise ValueError("No evaluation results available.")
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16)
        
        # Extract data for plotting
        models = list(self.results.keys())
        mae_scores = [self.results[model]['ml_metrics']['mae'] for model in models]
        r2_scores = [self.results[model]['ml_metrics']['r2'] for model in models]
        gini_scores = [self.results[model]['business_metrics']['gini_coefficient'] for model in models]
        lift_scores = [self.results[model]['business_metrics'].get('lift_at_20pct', 0) for model in models]
        
        # MAE comparison
        axes[0, 0].bar(models, mae_scores, color='skyblue')
        axes[0, 0].set_title('Mean Absolute Error (Lower is Better)')
        axes[0, 0].set_ylabel('MAE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # R² comparison
        axes[0, 1].bar(models, r2_scores, color='lightgreen')
        axes[0, 1].set_title('R² Score (Higher is Better)')
        axes[0, 1].set_ylabel('R²')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Gini coefficient comparison
        axes[1, 0].bar(models, gini_scores, color='lightcoral')
        axes[1, 0].set_title('Gini Coefficient (Higher is Better)')
        axes[1, 0].set_ylabel('Gini Coefficient')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Lift comparison
        axes[1, 1].bar(models, lift_scores, color='gold')
        axes[1, 1].set_title('Lift at 20th Percentile (Higher is Better)')
        axes[1, 1].set_ylabel('Lift')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_prediction_analysis(self, model_name: str, save_path: Optional[str] = None) -> None:
        """
        Create detailed prediction analysis plots for a specific model.
        
        Args:
            model_name: Name of the model to analyze
            save_path: Optional path to save the plot
        """
        if model_name not in self.results:
            raise ValueError(f"Model {model_name} not found in results.")
        
        results = self.results[model_name]
        y_test = results['predictions']['test']
        y_pred = results['predictions']['test']
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Prediction Analysis: {model_name}', fontsize=16)
        
        # Actual vs Predicted scatter plot
        axes[0, 0].scatter(y_test, y_pred, alpha=0.6)
        axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('Actual CLV')
        axes[0, 0].set_ylabel('Predicted CLV')
        axes[0, 0].set_title('Actual vs Predicted CLV')
        
        # Residuals plot
        residuals = y_test - y_pred
        axes[0, 1].scatter(y_pred, residuals, alpha=0.6)
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Predicted CLV')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residuals Plot')
        
        # Residuals histogram
        axes[1, 0].hist(residuals, bins=30, alpha=0.7, color='skyblue')
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Residuals Distribution')
        
        # Q-Q plot for residuals
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot of Residuals')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def main():
    """Main function for testing the evaluator."""
    # Create sample data
    np.random.seed(42)
    n_samples = 1000
    
    X = pd.DataFrame({
        'recency': np.random.exponential(30, n_samples),
        'frequency': np.random.poisson(10, n_samples),
        'total_amount': np.random.lognormal(5, 1, n_samples),
        'avg_amount': np.random.lognormal(4, 0.5, n_samples)
    })
    
    y = X['frequency'] * X['total_amount'] * np.random.uniform(0.8, 1.2, n_samples)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create evaluator
    config = {'cv_folds': 5}
    evaluator = CLVEvaluator(config)
    
    # Test with a simple model
    from sklearn.linear_model import LinearRegression
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate
    results = evaluator.evaluate_model(model, X_train, y_train, X_test, y_test, 'Linear Regression')
    
    print("Evaluation completed!")
    print(f"MAE: {results['ml_metrics']['mae']:.2f}")
    print(f"R²: {results['ml_metrics']['r2']:.3f}")
    print(f"Gini Coefficient: {results['business_metrics']['gini_coefficient']:.3f}")


if __name__ == "__main__":
    main()
