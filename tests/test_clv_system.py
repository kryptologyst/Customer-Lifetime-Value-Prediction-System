"""
Test suite for Customer Lifetime Value prediction system.

This module contains comprehensive tests for all components of the CLV prediction system.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import tempfile
import shutil

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.pipeline import CLVDataPipeline
from models.clv_models import (
    LinearRegressionCLV, GradientBoostingCLV, XGBoostCLV, 
    LightGBMCLV, BG_NBD_Gamma_Gamma_CLV, create_model
)
from eval.evaluator import CLVEvaluator
from eval.explainer import CLVExplainer


class TestCLVDataPipeline:
    """Test cases for CLV data pipeline."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config_path = "configs/config.yaml"
        self.pipeline = CLVDataPipeline(self.config_path)
    
    def test_pipeline_initialization(self):
        """Test pipeline initialization."""
        assert self.pipeline is not None
        assert self.pipeline.config is not None
    
    def test_synthetic_data_generation(self):
        """Test synthetic data generation."""
        data = self.pipeline.generate_synthetic_data()
        
        # Check data structure
        assert 'transactions' in data
        assert 'customers' in data
        assert 'catalog' in data
        
        # Check data types
        assert isinstance(data['transactions'], pd.DataFrame)
        assert isinstance(data['customers'], pd.DataFrame)
        assert isinstance(data['catalog'], pd.DataFrame)
        
        # Check data content
        assert len(data['customers']) > 0
        assert len(data['transactions']) > 0
        assert len(data['catalog']) > 0
    
    def test_data_preprocessing(self):
        """Test data preprocessing."""
        data = self.pipeline.generate_synthetic_data()
        processed_data = self.pipeline.preprocess_data(data)
        
        # Check that timestamps are properly converted
        assert pd.api.types.is_datetime64_any_dtype(processed_data['transactions']['timestamp'])
        assert pd.api.types.is_datetime64_any_dtype(processed_data['customers']['cohort_date'])
    
    def test_feature_engineering(self):
        """Test feature engineering."""
        data = self.pipeline.generate_synthetic_data()
        processed_data = self.pipeline.preprocess_data(data)
        features = self.pipeline.engineer_features(processed_data)
        
        # Check feature structure
        assert isinstance(features, pd.DataFrame)
        assert len(features) > 0
        
        # Check required features
        required_features = ['customer_id', 'recency', 'frequency', 'total_amount', 'clv']
        for feature in required_features:
            assert feature in features.columns
    
    def test_train_test_split(self):
        """Test train-test split."""
        data = self.pipeline.generate_synthetic_data()
        processed_data = self.pipeline.preprocess_data(data)
        features = self.pipeline.engineer_features(processed_data)
        
        train_features, test_features = self.pipeline.create_train_test_split(features)
        
        # Check split proportions
        total_samples = len(features)
        assert len(train_features) + len(test_features) == total_samples
        assert len(train_features) > len(test_features)
        
        # Check no overlap
        train_ids = set(train_features['customer_id'])
        test_ids = set(test_features['customer_id'])
        assert len(train_ids.intersection(test_ids)) == 0


class TestCLVModels:
    """Test cases for CLV prediction models."""
    
    def setup_method(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.n_samples = 100
        self.X = pd.DataFrame({
            'recency': np.random.exponential(30, self.n_samples),
            'frequency': np.random.poisson(10, self.n_samples),
            'total_amount': np.random.lognormal(5, 1, self.n_samples),
            'avg_amount': np.random.lognormal(4, 0.5, self.n_samples)
        })
        self.y = self.X['frequency'] * self.X['total_amount'] * np.random.uniform(0.8, 1.2, self.n_samples)
    
    def test_linear_regression_model(self):
        """Test linear regression model."""
        config = {'fit_intercept': True}
        model = LinearRegressionCLV(config)
        
        # Test fitting
        model.fit(self.X, self.y)
        assert model.is_fitted
        
        # Test prediction
        predictions = model.predict(self.X)
        assert len(predictions) == len(self.X)
        assert all(pred >= 0 for pred in predictions)  # CLV should be non-negative
        
        # Test evaluation
        metrics = model.evaluate(self.X, self.y)
        assert 'mae' in metrics
        assert 'rmse' in metrics
        assert 'r2' in metrics
        assert metrics['mae'] >= 0
        assert metrics['rmse'] >= 0
    
    def test_gradient_boosting_model(self):
        """Test gradient boosting model."""
        config = {'n_estimators': 10, 'max_depth': 3}
        model = GradientBoostingCLV(config)
        
        # Test fitting
        model.fit(self.X, self.y)
        assert model.is_fitted
        
        # Test prediction
        predictions = model.predict(self.X)
        assert len(predictions) == len(self.X)
        
        # Test feature importance
        importance_df = model.get_feature_importance()
        assert isinstance(importance_df, pd.DataFrame)
        assert 'feature' in importance_df.columns
        assert 'importance' in importance_df.columns
    
    def test_xgboost_model(self):
        """Test XGBoost model."""
        config = {'n_estimators': 10, 'max_depth': 3}
        model = XGBoostCLV(config)
        
        # Test fitting
        model.fit(self.X, self.y)
        assert model.is_fitted
        
        # Test prediction
        predictions = model.predict(self.X)
        assert len(predictions) == len(self.X)
        
        # Test feature importance
        importance_df = model.get_feature_importance()
        assert isinstance(importance_df, pd.DataFrame)
    
    def test_lightgbm_model(self):
        """Test LightGBM model."""
        config = {'n_estimators': 10, 'max_depth': 3}
        model = LightGBMCLV(config)
        
        # Test fitting
        model.fit(self.X, self.y)
        assert model.is_fitted
        
        # Test prediction
        predictions = model.predict(self.X)
        assert len(predictions) == len(self.X)
    
    def test_bg_nbd_gamma_gamma_model(self):
        """Test BG/NBD + Gamma-Gamma model."""
        config = {'alpha': 0.5, 'beta': 0.5, 'gamma': 0.5, 'delta': 0.5}
        model = BG_NBD_Gamma_Gamma_CLV(config)
        
        # Test fitting
        model.fit(self.X, self.y)
        assert model.is_fitted
        
        # Test prediction
        predictions = model.predict(self.X)
        assert len(predictions) == len(self.X)
    
    def test_model_factory(self):
        """Test model factory function."""
        # Test valid model creation
        models = ['linear_regression', 'gradient_boosting', 'xgboost', 'lightgbm']
        
        for model_name in models:
            model = create_model(model_name, {})
            assert model is not None
        
        # Test invalid model creation
        with pytest.raises(ValueError):
            create_model('invalid_model', {})


class TestCLVEvaluator:
    """Test cases for CLV evaluator."""
    
    def setup_method(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.n_samples = 100
        self.X = pd.DataFrame({
            'recency': np.random.exponential(30, self.n_samples),
            'frequency': np.random.poisson(10, self.n_samples),
            'total_amount': np.random.lognormal(5, 1, self.n_samples),
            'avg_amount': np.random.lognormal(4, 0.5, self.n_samples)
        })
        self.y = self.X['frequency'] * self.X['total_amount'] * np.random.uniform(0.8, 1.2, self.n_samples)
        
        # Split data
        from sklearn.model_selection import train_test_split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        self.config = {'cv_folds': 3}
        self.evaluator = CLVEvaluator(self.config)
    
    def test_evaluator_initialization(self):
        """Test evaluator initialization."""
        assert self.evaluator is not None
        assert self.evaluator.config is not None
    
    def test_model_evaluation(self):
        """Test model evaluation."""
        from sklearn.linear_model import LinearRegression
        
        class SimpleModel:
            def __init__(self, model):
                self.model = model
            
            def fit(self, X, y):
                self.model.fit(X, y)
                return self
            
            def predict(self, X):
                return self.model.predict(X)
        
        model = SimpleModel(LinearRegression())
        model.fit(self.X_train, self.y_train)
        
        evaluation = self.evaluator.evaluate_model(
            model, self.X_train, self.y_train, self.X_test, self.y_test, 'Linear Regression'
        )
        
        # Check evaluation structure
        assert 'model_name' in evaluation
        assert 'ml_metrics' in evaluation
        assert 'business_metrics' in evaluation
        assert 'advanced_metrics' in evaluation
        assert 'cv_scores' in evaluation
        
        # Check ML metrics
        ml_metrics = evaluation['ml_metrics']
        assert 'mae' in ml_metrics
        assert 'rmse' in ml_metrics
        assert 'r2' in ml_metrics
        assert 'mape' in ml_metrics
        assert 'smape' in ml_metrics
        
        # Check business metrics
        business_metrics = evaluation['business_metrics']
        assert 'gini_coefficient' in business_metrics
    
    def test_leaderboard_creation(self):
        """Test leaderboard creation."""
        # Create multiple model evaluations
        from sklearn.linear_model import LinearRegression
        from sklearn.ensemble import RandomForestRegressor
        
        models = [
            ('Linear Regression', LinearRegression()),
            ('Random Forest', RandomForestRegressor(n_estimators=10, random_state=42))
        ]
        
        for model_name, model in models:
            class SimpleModel:
                def __init__(self, model):
                    self.model = model
                
                def fit(self, X, y):
                    self.model.fit(X, y)
                    return self
                
                def predict(self, X):
                    return self.model.predict(X)
            
            wrapped_model = SimpleModel(model)
            wrapped_model.fit(self.X_train, self.y_train)
            
            evaluation = self.evaluator.evaluate_model(
                wrapped_model, self.X_train, self.y_train, self.X_test, self.y_test, model_name
            )
        
        # Create leaderboard
        leaderboard = self.evaluator.create_leaderboard()
        
        # Check leaderboard structure
        assert isinstance(leaderboard, pd.DataFrame)
        assert len(leaderboard) == len(models)
        assert 'model' in leaderboard.columns
        assert 'mae' in leaderboard.columns
        assert 'r2' in leaderboard.columns
        assert 'overall_rank' in leaderboard.columns


class TestCLVExplainer:
    """Test cases for CLV explainer."""
    
    def setup_method(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.n_samples = 100
        self.X = pd.DataFrame({
            'recency': np.random.exponential(30, self.n_samples),
            'frequency': np.random.poisson(10, self.n_samples),
            'total_amount': np.random.lognormal(5, 1, self.n_samples),
            'avg_amount': np.random.lognormal(4, 0.5, self.n_samples)
        })
        self.y = self.X['frequency'] * self.X['total_amount'] * np.random.uniform(0.8, 1.2, self.n_samples)
        
        # Split data
        from sklearn.model_selection import train_test_split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        self.config = {}
        self.explainer = CLVExplainer(self.config)
    
    def test_explainer_initialization(self):
        """Test explainer initialization."""
        assert self.explainer is not None
        assert self.explainer.config is not None
    
    def test_model_explanation(self):
        """Test model explanation generation."""
        from sklearn.ensemble import RandomForestRegressor
        
        class SimpleModel:
            def __init__(self, model):
                self.model = model
            
            def fit(self, X, y):
                self.model.fit(X, y)
                return self
            
            def predict(self, X):
                return self.model.predict(X)
        
        model = SimpleModel(RandomForestRegressor(n_estimators=10, random_state=42))
        model.fit(self.X_train, self.y_train)
        
        explanation = self.explainer.explain_model(
            model, self.X_train, self.y_train, self.X_test, 'Random Forest'
        )
        
        # Check explanation structure
        assert 'model_name' in explanation
        assert explanation['model_name'] == 'Random Forest'
        
        # At least one explanation component should be present
        explanation_components = [
            'shap_values', 'feature_importance', 'uncertainty_analysis', 'feature_interactions'
        ]
        
        present_components = [comp for comp in explanation_components 
                           if explanation[comp] is not None]
        assert len(present_components) > 0


class TestIntegration:
    """Integration tests for the complete pipeline."""
    
    def test_end_to_end_pipeline(self):
        """Test complete end-to-end pipeline."""
        # Create temporary directory for test outputs
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Initialize pipeline
            pipeline = CLVDataPipeline("configs/config.yaml")
            
            # Generate data
            data = pipeline.generate_synthetic_data()
            processed_data = pipeline.preprocess_data(data)
            features = pipeline.engineer_features(processed_data)
            
            # Create train-test split
            train_features, test_features = pipeline.create_train_test_split(features)
            
            # Prepare features
            feature_cols = [col for col in train_features.columns 
                           if col not in ['customer_id', 'clv', 'clv_quartile']]
            X_train = train_features[feature_cols]
            y_train = train_features['clv']
            X_test = test_features[feature_cols]
            y_test = test_features['clv']
            
            # Train model
            model = LinearRegressionCLV({'fit_intercept': True})
            model.fit(X_train, y_train)
            
            # Evaluate model
            evaluator = CLVEvaluator({'cv_folds': 3})
            evaluation = evaluator.evaluate_model(
                model, X_train, y_train, X_test, y_test, 'Linear Regression'
            )
            
            # Generate explanations
            explainer = CLVExplainer({})
            explanation = explainer.explain_model(
                model, X_train, y_train, X_test, 'Linear Regression'
            )
            
            # Check that everything completed successfully
            assert evaluation is not None
            assert explanation is not None
            assert evaluation['ml_metrics']['mae'] >= 0
            assert evaluation['ml_metrics']['r2'] <= 1


if __name__ == "__main__":
    pytest.main([__file__])
