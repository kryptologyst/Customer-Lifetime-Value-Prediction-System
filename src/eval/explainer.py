"""
Explainability module for Customer Lifetime Value prediction.

This module provides SHAP explanations, feature importance analysis,
and uncertainty quantification for CLV prediction models.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import cross_val_predict
from sklearn.ensemble import RandomForestRegressor
from omegaconf import OmegaConf

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CLVExplainer:
    """
    Comprehensive explainability module for CLV prediction models.
    
    Provides SHAP explanations, feature importance, and uncertainty quantification.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the explainer.
        
        Args:
            config: Configuration parameters
        """
        self.config = config
        self.explanations = {}
        self.feature_importance = {}
        
    def explain_model(self, model, X_train: pd.DataFrame, y_train: pd.Series,
                     X_test: pd.DataFrame, model_name: str) -> Dict[str, Any]:
        """
        Generate comprehensive explanations for a model.
        
        Args:
            model: Trained CLV model
            X_train: Training features
            y_train: Training targets
            X_test: Test features
            model_name: Name of the model
            
        Returns:
            Dictionary containing all explanations
        """
        logger.info(f"Generating explanations for {model_name}...")
        
        explanations = {
            'model_name': model_name,
            'shap_values': None,
            'feature_importance': None,
            'uncertainty_analysis': None,
            'feature_interactions': None
        }
        
        # Generate SHAP explanations
        try:
            shap_explanations = self._generate_shap_explanations(model, X_train, X_test)
            explanations['shap_values'] = shap_explanations
        except Exception as e:
            logger.warning(f"SHAP explanations failed for {model_name}: {e}")
        
        # Generate feature importance
        try:
            feature_importance = self._generate_feature_importance(model, X_train, y_train)
            explanations['feature_importance'] = feature_importance
        except Exception as e:
            logger.warning(f"Feature importance failed for {model_name}: {e}")
        
        # Generate uncertainty analysis
        try:
            uncertainty_analysis = self._generate_uncertainty_analysis(model, X_train, y_train, X_test)
            explanations['uncertainty_analysis'] = uncertainty_analysis
        except Exception as e:
            logger.warning(f"Uncertainty analysis failed for {model_name}: {e}")
        
        # Generate feature interactions
        try:
            feature_interactions = self._generate_feature_interactions(model, X_train, X_test)
            explanations['feature_interactions'] = feature_interactions
        except Exception as e:
            logger.warning(f"Feature interactions failed for {model_name}: {e}")
        
        self.explanations[model_name] = explanations
        return explanations
    
    def _generate_shap_explanations(self, model, X_train: pd.DataFrame, 
                                  X_test: pd.DataFrame) -> Dict[str, Any]:
        """Generate SHAP explanations for the model."""
        logger.info("Generating SHAP explanations...")
        
        # Create SHAP explainer
        try:
            # For tree-based models, use TreeExplainer
            if hasattr(model, 'feature_importances_'):
                explainer = shap.TreeExplainer(model.model)
                shap_values = explainer.shap_values(X_test)
            else:
                # For other models, use KernelExplainer with a sample
                sample_size = min(100, len(X_train))
                sample_indices = np.random.choice(len(X_train), sample_size, replace=False)
                X_sample = X_train.iloc[sample_indices]
                
                explainer = shap.KernelExplainer(model.predict, X_sample)
                shap_values = explainer.shap_values(X_test)
        except Exception as e:
            logger.warning(f"SHAP TreeExplainer failed, trying KernelExplainer: {e}")
            # Fallback to KernelExplainer
            sample_size = min(50, len(X_train))
            sample_indices = np.random.choice(len(X_train), sample_size, replace=False)
            X_sample = X_train.iloc[sample_indices]
            
            explainer = shap.KernelExplainer(model.predict, X_sample)
            shap_values = explainer.shap_values(X_test)
        
        # Calculate summary statistics
        shap_summary = {
            'shap_values': shap_values,
            'explainer': explainer,
            'feature_names': X_test.columns.tolist(),
            'mean_shap_values': np.mean(np.abs(shap_values), axis=0),
            'feature_importance': np.mean(np.abs(shap_values), axis=0)
        }
        
        return shap_summary
    
    def _generate_feature_importance(self, model, X_train: pd.DataFrame, 
                                   y_train: pd.Series) -> Dict[str, Any]:
        """Generate feature importance analysis."""
        logger.info("Generating feature importance...")
        
        importance_analysis = {}
        
        # Model-specific feature importance
        if hasattr(model, 'get_feature_importance'):
            importance_df = model.get_feature_importance()
            importance_analysis['model_importance'] = importance_df
        elif hasattr(model.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': X_train.columns,
                'importance': model.model.feature_importances_
            }).sort_values('importance', ascending=False)
            importance_analysis['model_importance'] = importance_df
        
        # Permutation importance
        try:
            from sklearn.inspection import permutation_importance
            perm_importance = permutation_importance(
                model.model, X_train, y_train, 
                n_repeats=10, random_state=42
            )
            
            perm_importance_df = pd.DataFrame({
                'feature': X_train.columns,
                'importance': perm_importance.importances_mean,
                'std': perm_importance.importances_std
            }).sort_values('importance', ascending=False)
            
            importance_analysis['permutation_importance'] = perm_importance_df
        except Exception as e:
            logger.warning(f"Permutation importance failed: {e}")
        
        return importance_analysis
    
    def _generate_uncertainty_analysis(self, model, X_train: pd.DataFrame, 
                                     y_train: pd.Series, X_test: pd.DataFrame) -> Dict[str, Any]:
        """Generate uncertainty quantification analysis."""
        logger.info("Generating uncertainty analysis...")
        
        uncertainty_analysis = {}
        
        # Cross-validation predictions for uncertainty estimation
        try:
            cv_predictions = cross_val_predict(
                model.model, X_train, y_train, 
                cv=5, method='predict'
            )
            
            # Calculate prediction intervals
            residuals = y_train - cv_predictions
            residual_std = np.std(residuals)
            
            # Predictions with uncertainty
            predictions = model.predict(X_test)
            prediction_intervals = {
                'predictions': predictions,
                'lower_95': predictions - 1.96 * residual_std,
                'upper_95': predictions + 1.96 * residual_std,
                'lower_90': predictions - 1.645 * residual_std,
                'upper_90': predictions + 1.645 * residual_std,
                'uncertainty': residual_std
            }
            
            uncertainty_analysis['prediction_intervals'] = prediction_intervals
            
        except Exception as e:
            logger.warning(f"Uncertainty analysis failed: {e}")
        
        # Bootstrap uncertainty (if computationally feasible)
        try:
            bootstrap_predictions = self._bootstrap_predictions(model, X_test, n_bootstrap=50)
            uncertainty_analysis['bootstrap_uncertainty'] = bootstrap_predictions
        except Exception as e:
            logger.warning(f"Bootstrap uncertainty failed: {e}")
        
        return uncertainty_analysis
    
    def _bootstrap_predictions(self, model, X_test: pd.DataFrame, 
                             n_bootstrap: int = 50) -> Dict[str, np.ndarray]:
        """Generate bootstrap predictions for uncertainty quantification."""
        bootstrap_preds = []
        
        for i in range(n_bootstrap):
            # Bootstrap sample
            sample_indices = np.random.choice(len(X_test), len(X_test), replace=True)
            X_bootstrap = X_test.iloc[sample_indices]
            
            # Make predictions
            pred = model.predict(X_bootstrap)
            bootstrap_preds.append(pred)
        
        bootstrap_preds = np.array(bootstrap_preds)
        
        return {
            'bootstrap_predictions': bootstrap_preds,
            'mean_predictions': np.mean(bootstrap_preds, axis=0),
            'std_predictions': np.std(bootstrap_preds, axis=0),
            'lower_95': np.percentile(bootstrap_preds, 2.5, axis=0),
            'upper_95': np.percentile(bootstrap_preds, 97.5, axis=0)
        }
    
    def _generate_feature_interactions(self, model, X_train: pd.DataFrame, 
                                     X_test: pd.DataFrame) -> Dict[str, Any]:
        """Generate feature interaction analysis."""
        logger.info("Generating feature interactions...")
        
        interaction_analysis = {}
        
        # Calculate pairwise feature interactions using SHAP
        try:
            if hasattr(model, 'feature_importances_'):
                explainer = shap.TreeExplainer(model.model)
                shap_values = explainer.shap_values(X_test)
                
                # Calculate interaction values
                interaction_values = shap.TreeExplainer(model.model).shap_interaction_values(X_test)
                
                interaction_analysis['shap_interactions'] = {
                    'interaction_values': interaction_values,
                    'feature_names': X_test.columns.tolist()
                }
        except Exception as e:
            logger.warning(f"SHAP interactions failed: {e}")
        
        # Simple correlation-based interactions
        try:
            feature_correlations = X_train.corr()
            interaction_analysis['feature_correlations'] = feature_correlations
        except Exception as e:
            logger.warning(f"Feature correlations failed: {e}")
        
        return interaction_analysis
    
    def plot_shap_summary(self, model_name: str, save_path: Optional[str] = None) -> None:
        """Plot SHAP summary for a specific model."""
        if model_name not in self.explanations:
            raise ValueError(f"Model {model_name} not found in explanations.")
        
        explanations = self.explanations[model_name]
        if explanations['shap_values'] is None:
            logger.warning(f"No SHAP values available for {model_name}")
            return
        
        shap_summary = explanations['shap_values']
        
        # Create SHAP summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_summary['shap_values'], 
            shap_summary['explainer'].expected_value,
            feature_names=shap_summary['feature_names'],
            show=False
        )
        plt.title(f'SHAP Summary Plot: {model_name}')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_feature_importance(self, model_name: str, save_path: Optional[str] = None) -> None:
        """Plot feature importance for a specific model."""
        if model_name not in self.explanations:
            raise ValueError(f"Model {model_name} not found in explanations.")
        
        explanations = self.explanations[model_name]
        if explanations['feature_importance'] is None:
            logger.warning(f"No feature importance available for {model_name}")
            return
        
        importance_data = explanations['feature_importance']
        
        # Create subplots for different importance measures
        n_plots = len(importance_data)
        fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 6))
        if n_plots == 1:
            axes = [axes]
        
        for i, (importance_type, importance_df) in enumerate(importance_data.items()):
            if isinstance(importance_df, pd.DataFrame):
                # Plot top 10 features
                top_features = importance_df.head(10)
                
                axes[i].barh(range(len(top_features)), top_features['importance'])
                axes[i].set_yticks(range(len(top_features)))
                axes[i].set_yticklabels(top_features['feature'])
                axes[i].set_xlabel('Importance')
                axes[i].set_title(f'{importance_type.replace("_", " ").title()}')
                axes[i].invert_yaxis()
        
        plt.suptitle(f'Feature Importance: {model_name}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_uncertainty_analysis(self, model_name: str, save_path: Optional[str] = None) -> None:
        """Plot uncertainty analysis for a specific model."""
        if model_name not in self.explanations:
            raise ValueError(f"Model {model_name} not found in explanations.")
        
        explanations = self.explanations[model_name]
        if explanations['uncertainty_analysis'] is None:
            logger.warning(f"No uncertainty analysis available for {model_name}")
            return
        
        uncertainty_data = explanations['uncertainty_analysis']
        
        if 'prediction_intervals' in uncertainty_data:
            intervals = uncertainty_data['prediction_intervals']
            
            plt.figure(figsize=(12, 6))
            
            # Plot predictions with confidence intervals
            x = range(len(intervals['predictions']))
            plt.plot(x, intervals['predictions'], 'b-', label='Predictions', alpha=0.7)
            plt.fill_between(x, intervals['lower_95'], intervals['upper_95'], 
                           alpha=0.3, color='blue', label='95% Confidence Interval')
            plt.fill_between(x, intervals['lower_90'], intervals['upper_90'], 
                           alpha=0.2, color='blue', label='90% Confidence Interval')
            
            plt.xlabel('Sample Index')
            plt.ylabel('Predicted CLV')
            plt.title(f'Prediction Uncertainty: {model_name}')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_explanation_report(self, model_name: str) -> str:
        """
        Generate a comprehensive explanation report for a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            String containing the explanation report
        """
        if model_name not in self.explanations:
            raise ValueError(f"Model {model_name} not found in explanations.")
        
        explanations = self.explanations[model_name]
        report = f"# Model Explanation Report: {model_name}\n\n"
        
        # Feature importance section
        if explanations['feature_importance']:
            report += "## Feature Importance\n\n"
            for importance_type, importance_df in explanations['feature_importance'].items():
                if isinstance(importance_df, pd.DataFrame):
                    report += f"### {importance_type.replace('_', ' ').title()}\n\n"
                    report += importance_df.head(10).to_string(index=False)
                    report += "\n\n"
        
        # SHAP summary
        if explanations['shap_values']:
            shap_summary = explanations['shap_values']
            report += "## SHAP Analysis\n\n"
            report += f"Mean absolute SHAP values by feature:\n\n"
            
            feature_importance = pd.DataFrame({
                'feature': shap_summary['feature_names'],
                'mean_abs_shap': shap_summary['mean_shap_values']
            }).sort_values('mean_abs_shap', ascending=False)
            
            report += feature_importance.to_string(index=False)
            report += "\n\n"
        
        # Uncertainty analysis
        if explanations['uncertainty_analysis']:
            uncertainty_data = explanations['uncertainty_analysis']
            report += "## Uncertainty Analysis\n\n"
            
            if 'prediction_intervals' in uncertainty_data:
                intervals = uncertainty_data['prediction_intervals']
                report += f"Prediction uncertainty (std): {intervals['uncertainty']:.2f}\n"
                report += f"95% confidence interval width: {np.mean(intervals['upper_95'] - intervals['lower_95']):.2f}\n\n"
        
        return report


def main():
    """Main function for testing the explainer."""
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
    
    # Create explainer
    config = {}
    explainer = CLVExplainer(config)
    
    # Test with a simple model
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    
    # Create a simple wrapper
    class SimpleModel:
        def __init__(self, model):
            self.model = model
        
        def predict(self, X):
            return self.model.predict(X)
    
    wrapped_model = SimpleModel(model)
    
    # Generate explanations
    explanations = explainer.explain_model(wrapped_model, X_train, y_train, X_test, 'Random Forest')
    
    print("Explanation generation completed!")
    print(f"Generated explanations for {len(explanations)} components")


if __name__ == "__main__":
    main()
