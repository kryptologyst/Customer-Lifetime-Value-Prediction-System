#!/usr/bin/env python3
"""
Complete Customer Lifetime Value Prediction System Demo

This script demonstrates the full capabilities of the modernized CLV prediction system
by running through the entire pipeline: data generation, model training, evaluation,
and explanation generation.
"""

import sys
import logging
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data.pipeline import CLVDataPipeline
from models.clv_models import create_model, CLVModelEnsemble
from eval.evaluator import CLVEvaluator
from eval.explainer import CLVExplainer
from utils.helpers import set_random_seeds, format_currency, generate_model_report

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """Demonstrate the complete CLV prediction system."""
    logger.info("=" * 80)
    logger.info("CUSTOMER LIFETIME VALUE PREDICTION SYSTEM DEMO")
    logger.info("=" * 80)
    
    # Set random seeds for reproducibility
    set_random_seeds(42)
    logger.info("✓ Random seeds set for reproducibility")
    
    # Step 1: Initialize data pipeline
    logger.info("\n1. INITIALIZING DATA PIPELINE")
    logger.info("-" * 40)
    
    pipeline = CLVDataPipeline("configs/config.yaml")
    logger.info("✓ Data pipeline initialized")
    
    # Step 2: Generate synthetic data
    logger.info("\n2. GENERATING SYNTHETIC DATA")
    logger.info("-" * 40)
    
    data = pipeline.generate_synthetic_data()
    logger.info(f"✓ Generated data for {len(data['customers'])} customers")
    logger.info(f"✓ Generated {len(data['transactions'])} transactions")
    logger.info(f"✓ Generated {len(data['catalog'])} products")
    
    # Step 3: Preprocess data
    logger.info("\n3. PREPROCESSING DATA")
    logger.info("-" * 40)
    
    processed_data = pipeline.preprocess_data(data)
    logger.info("✓ Data preprocessed successfully")
    
    # Step 4: Engineer features
    logger.info("\n4. ENGINEERING FEATURES")
    logger.info("-" * 40)
    
    features = pipeline.engineer_features(processed_data)
    logger.info(f"✓ Engineered {len(features.columns)} features for {len(features)} customers")
    
    # Display feature summary
    logger.info("\nFeature Summary:")
    logger.info(f"  - Average CLV: {format_currency(features['clv'].mean())}")
    logger.info(f"  - Average Frequency: {features['frequency'].mean():.1f}")
    logger.info(f"  - Average Recency: {features['recency'].mean():.1f} days")
    logger.info(f"  - Average Total Amount: {format_currency(features['total_amount'].mean())}")
    
    # Step 5: Create train-test split
    logger.info("\n5. CREATING TRAIN-TEST SPLIT")
    logger.info("-" * 40)
    
    train_features, test_features = pipeline.create_train_test_split(features)
    logger.info(f"✓ Training set: {len(train_features)} customers")
    logger.info(f"✓ Test set: {len(test_features)} customers")
    
    # Prepare features and target
    feature_cols = [col for col in train_features.columns 
                   if col not in ['customer_id', 'clv', 'clv_quartile']]
    X_train = train_features[feature_cols]
    y_train = train_features['clv']
    X_test = test_features[feature_cols]
    y_test = test_features['clv']
    
    logger.info(f"✓ Using {len(feature_cols)} features for modeling")
    
    # Step 6: Train multiple models
    logger.info("\n6. TRAINING MODELS")
    logger.info("-" * 40)
    
    models_to_train = [
        ('Linear Regression', 'linear_regression'),
        ('Gradient Boosting', 'gradient_boosting'),
        ('XGBoost', 'xgboost'),
        ('LightGBM', 'lightgbm')
    ]
    
    trained_models = {}
    
    for model_name, model_type in models_to_train:
        logger.info(f"Training {model_name}...")
        
        try:
            # Create model
            model_config = {'n_estimators': 50} if 'boosting' in model_type else {}
            model = create_model(model_type, model_config)
            
            # Train model
            model.fit(X_train, y_train)
            trained_models[model_name] = model
            logger.info(f"✓ {model_name} trained successfully")
            
        except Exception as e:
            logger.error(f"✗ Failed to train {model_name}: {e}")
    
    # Step 7: Create ensemble model
    logger.info("\n7. CREATING ENSEMBLE MODEL")
    logger.info("-" * 40)
    
    if len(trained_models) > 1:
        ensemble_models = list(trained_models.values())
        ensemble = CLVModelEnsemble(ensemble_models)
        ensemble.fit(X_train, y_train)
        trained_models['Ensemble'] = ensemble
        logger.info("✓ Ensemble model created successfully")
    
    # Step 8: Evaluate models
    logger.info("\n8. EVALUATING MODELS")
    logger.info("-" * 40)
    
    evaluator = CLVEvaluator({'cv_folds': 3})
    evaluations = {}
    
    for model_name, model in trained_models.items():
        logger.info(f"Evaluating {model_name}...")
        
        evaluation = evaluator.evaluate_model(
            model, X_train, y_train, X_test, y_test, model_name
        )
        evaluations[model_name] = evaluation
        
        # Display key metrics
        mae = evaluation['ml_metrics']['mae']
        r2 = evaluation['ml_metrics']['r2']
        gini = evaluation['business_metrics']['gini_coefficient']
        
        logger.info(f"✓ {model_name}:")
        logger.info(f"    MAE: {format_currency(mae)}")
        logger.info(f"    R²: {r2:.3f}")
        logger.info(f"    Gini: {gini:.3f}")
    
    # Step 9: Create leaderboard
    logger.info("\n9. MODEL LEADERBOARD")
    logger.info("-" * 40)
    
    leaderboard = evaluator.create_leaderboard()
    logger.info("Model Performance Ranking:")
    
    for i, (_, row) in enumerate(leaderboard.iterrows(), 1):
        logger.info(f"{i}. {row['model']}: MAE={format_currency(row['mae'])}, R²={row['r2']:.3f}")
    
    # Step 10: Generate explanations
    logger.info("\n10. GENERATING MODEL EXPLANATIONS")
    logger.info("-" * 40)
    
    explainer = CLVExplainer({})
    explanations = {}
    
    # Generate explanations for the best model
    best_model_name = leaderboard.iloc[0]['model']
    best_model = trained_models[best_model_name]
    
    logger.info(f"Generating explanations for best model: {best_model_name}")
    
    try:
        explanation = explainer.explain_model(
            best_model, X_train, y_train, X_test, best_model_name
        )
        explanations[best_model_name] = explanation
        logger.info("✓ Model explanations generated successfully")
        
        # Display feature importance if available
        if explanation['feature_importance']:
            logger.info("\nTop 5 Most Important Features:")
            for importance_type, importance_df in explanation['feature_importance'].items():
                if isinstance(importance_df, pd.DataFrame):
                    top_features = importance_df.head(5)
                    for _, row in top_features.iterrows():
                        logger.info(f"  - {row['feature']}: {row['importance']:.3f}")
                    break
        
    except Exception as e:
        logger.warning(f"Could not generate explanations: {e}")
    
    # Step 11: Demonstrate predictions
    logger.info("\n11. SAMPLE PREDICTIONS")
    logger.info("-" * 40)
    
    # Select a few test samples
    sample_indices = np.random.choice(len(X_test), min(5, len(X_test)), replace=False)
    sample_X = X_test.iloc[sample_indices]
    sample_y = y_test.iloc[sample_indices]
    
    logger.info("Sample Predictions (Best Model):")
    predictions = best_model.predict(sample_X)
    
    for i, (idx, actual, pred) in enumerate(zip(sample_indices, sample_y, predictions)):
        logger.info(f"  Customer {idx}: Actual={format_currency(actual)}, Predicted={format_currency(pred)}")
    
    # Step 12: Business insights
    logger.info("\n12. BUSINESS INSIGHTS")
    logger.info("-" * 40)
    
    # Customer segmentation
    high_value_threshold = np.percentile(features['clv'], 80)
    high_value_customers = features[features['clv'] >= high_value_threshold]
    
    logger.info(f"High-Value Customers (Top 20%):")
    logger.info(f"  - Count: {len(high_value_customers)} customers")
    logger.info(f"  - Average CLV: {format_currency(high_value_customers['clv'].mean())}")
    logger.info(f"  - Average Frequency: {high_value_customers['frequency'].mean():.1f}")
    logger.info(f"  - Average Recency: {high_value_customers['recency'].mean():.1f} days")
    
    # Revenue concentration
    total_revenue = features['clv'].sum()
    top_20_revenue = high_value_customers['clv'].sum()
    concentration = top_20_revenue / total_revenue
    
    logger.info(f"\nRevenue Concentration:")
    logger.info(f"  - Top 20% customers generate {concentration:.1%} of total revenue")
    
    # Step 13: Summary
    logger.info("\n13. SYSTEM SUMMARY")
    logger.info("-" * 40)
    
    logger.info("✓ Data Pipeline: Synthetic data generated and processed")
    logger.info("✓ Feature Engineering: RFM and temporal features created")
    logger.info(f"✓ Model Training: {len(trained_models)} models trained")
    logger.info("✓ Model Evaluation: Comprehensive metrics calculated")
    logger.info("✓ Model Explanation: SHAP and feature importance generated")
    logger.info("✓ Business Analytics: Customer segmentation and insights")
    
    logger.info(f"\nBest Performing Model: {best_model_name}")
    best_evaluation = evaluations[best_model_name]
    logger.info(f"  - MAE: {format_currency(best_evaluation['ml_metrics']['mae'])}")
    logger.info(f"  - R²: {best_evaluation['ml_metrics']['r2']:.3f}")
    logger.info(f"  - Gini Coefficient: {best_evaluation['business_metrics']['gini_coefficient']:.3f}")
    
    logger.info("\n" + "=" * 80)
    logger.info("CLV PREDICTION SYSTEM DEMO COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80)
    
    logger.info("\nNext Steps:")
    logger.info("1. Run 'streamlit run demo/app.py' for interactive demo")
    logger.info("2. Modify configs/config.yaml for different settings")
    logger.info("3. Add your own data to data/raw/ directory")
    logger.info("4. Explore the outputs/ directory for detailed results")
    
    logger.info("\n⚠️  REMEMBER: This is for research and educational purposes only.")
    logger.info("   Do not use predictions for automated business decisions without human review.")


if __name__ == "__main__":
    main()
