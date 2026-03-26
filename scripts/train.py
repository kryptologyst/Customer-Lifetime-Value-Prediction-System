#!/usr/bin/env python3
"""
Main training script for Customer Lifetime Value prediction.

This script orchestrates the entire CLV prediction pipeline including
data generation, model training, evaluation, and explanation generation.
"""

import logging
import sys
from pathlib import Path
import argparse
import yaml
from omegaconf import OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data.pipeline import CLVDataPipeline
from models.clv_models import create_model, CLVModelEnsemble
from eval.evaluator import CLVEvaluator
from eval.explainer import CLVExplainer

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/clv_training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train CLV prediction models')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--models', nargs='+', 
                       default=['linear_regression', 'gradient_boosting', 'xgboost', 'lightgbm'],
                       help='Models to train')
    parser.add_argument('--output-dir', type=str, default='outputs',
                       help='Output directory for results')
    parser.add_argument('--generate-data', action='store_true',
                       help='Generate synthetic data')
    parser.add_argument('--save-models', action='store_true',
                       help='Save trained models')
    
    args = parser.parse_args()
    
    # Load configuration
    config = OmegaConf.load(args.config)
    logger.info(f"Loaded configuration from {args.config}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Initialize data pipeline
    logger.info("Initializing data pipeline...")
    pipeline = CLVDataPipeline(args.config)
    
    # Generate or load data
    if args.generate_data:
        logger.info("Generating synthetic data...")
        data = pipeline.generate_synthetic_data()
        processed_data = pipeline.preprocess_data(data)
        features = pipeline.engineer_features(processed_data)
        
        # Save data
        data_dir = output_dir / "data"
        data_dir.mkdir(exist_ok=True)
        
        for data_type, df in data.items():
            df.to_csv(data_dir / f"{data_type}.csv", index=False)
            logger.info(f"Saved {data_type} data: {len(df)} records")
        
        features.to_csv(data_dir / "features.csv", index=False)
        logger.info(f"Saved features: {len(features)} customers")
        
    else:
        logger.info("Loading existing data...")
        # Load existing data (implementation would go here)
        raise NotImplementedError("Data loading from files not implemented yet")
    
    # Create train-test split
    logger.info("Creating train-test split...")
    train_features, test_features = pipeline.create_train_test_split(features)
    
    # Prepare features and target
    feature_cols = [col for col in train_features.columns 
                   if col not in ['customer_id', 'clv', 'clv_quartile']]
    X_train = train_features[feature_cols]
    y_train = train_features['clv']
    X_test = test_features[feature_cols]
    y_test = test_features['clv']
    
    logger.info(f"Training set: {len(X_train)} customers")
    logger.info(f"Test set: {len(X_test)} customers")
    logger.info(f"Features: {len(feature_cols)} features")
    
    # Initialize evaluator and explainer
    evaluator = CLVEvaluator(config.evaluation.comprehensive)
    explainer = CLVExplainer({})
    
    # Train models
    trained_models = {}
    evaluations = {}
    explanations = {}
    
    for model_name in args.models:
        logger.info(f"Training {model_name}...")
        
        try:
            # Create model
            model_config = config.model.get(model_name, {})
            model = create_model(model_name, model_config)
            
            # Train model
            model.fit(X_train, y_train)
            
            # Evaluate model
            evaluation = evaluator.evaluate_model(
                model, X_train, y_train, X_test, y_test, model_name
            )
            
            # Generate explanations
            explanation = explainer.explain_model(
                model, X_train, y_train, X_test, model_name
            )
            
            # Store results
            trained_models[model_name] = model
            evaluations[model_name] = evaluation
            explanations[model_name] = explanation
            
            logger.info(f"Completed training {model_name}")
            logger.info(f"MAE: {evaluation['ml_metrics']['mae']:.2f}")
            logger.info(f"R²: {evaluation['ml_metrics']['r2']:.3f}")
            logger.info(f"Gini: {evaluation['business_metrics']['gini_coefficient']:.3f}")
            
        except Exception as e:
            logger.error(f"Failed to train {model_name}: {e}")
            continue
    
    # Create ensemble model
    if len(trained_models) > 1:
        logger.info("Creating ensemble model...")
        
        ensemble_models = list(trained_models.values())
        ensemble = CLVModelEnsemble(ensemble_models)
        ensemble.fit(X_train, y_train)
        
        # Evaluate ensemble
        ensemble_evaluation = evaluator.evaluate_model(
            ensemble, X_train, y_train, X_test, y_test, 'Ensemble'
        )
        
        # Generate explanations for ensemble
        ensemble_explanation = explainer.explain_model(
            ensemble, X_train, y_train, X_test, 'Ensemble'
        )
        
        trained_models['Ensemble'] = ensemble
        evaluations['Ensemble'] = ensemble_evaluation
        explanations['Ensemble'] = ensemble_explanation
        
        logger.info("Ensemble model completed")
        logger.info(f"MAE: {ensemble_evaluation['ml_metrics']['mae']:.2f}")
        logger.info(f"R²: {ensemble_evaluation['ml_metrics']['r2']:.3f}")
    
    # Generate results
    logger.info("Generating results...")
    
    # Create leaderboard
    leaderboard = evaluator.create_leaderboard()
    leaderboard.to_csv(output_dir / "leaderboard.csv", index=False)
    logger.info("Saved leaderboard")
    
    # Save detailed results
    results_dir = output_dir / "results"
    results_dir.mkdir(exist_ok=True)
    
    for model_name, evaluation in evaluations.items():
        # Save evaluation metrics
        metrics_file = results_dir / f"{model_name}_metrics.yaml"
        with open(metrics_file, 'w') as f:
            yaml.dump(evaluation, f, default_flow_style=False)
        
        # Save predictions
        predictions_file = results_dir / f"{model_name}_predictions.csv"
        predictions_df = pd.DataFrame({
            'actual': y_test,
            'predicted': evaluation['predictions']['test']
        })
        predictions_df.to_csv(predictions_file, index=False)
    
    # Generate visualizations
    logger.info("Generating visualizations...")
    
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(exist_ok=True)
    
    # Model comparison plot
    evaluator.plot_model_comparison(save_path=viz_dir / "model_comparison.png")
    
    # Individual model analysis plots
    for model_name in evaluations.keys():
        evaluator.plot_prediction_analysis(
            model_name, 
            save_path=viz_dir / f"{model_name}_analysis.png"
        )
        
        # SHAP plots
        if model_name in explanations and explanations[model_name]['shap_values']:
            explainer.plot_shap_summary(
                model_name,
                save_path=viz_dir / f"{model_name}_shap.png"
            )
        
        # Feature importance plots
        if model_name in explanations and explanations[model_name]['feature_importance']:
            explainer.plot_feature_importance(
                model_name,
                save_path=viz_dir / f"{model_name}_importance.png"
            )
    
    # Save models if requested
    if args.save_models:
        logger.info("Saving trained models...")
        models_dir = output_dir / "models"
        models_dir.mkdir(exist_ok=True)
        
        for model_name, model in trained_models.items():
            model_file = models_dir / f"{model_name}_model.pkl"
            import pickle
            with open(model_file, 'wb') as f:
                pickle.dump(model, f)
            logger.info(f"Saved {model_name} model")
    
    # Generate summary report
    logger.info("Generating summary report...")
    
    report_file = output_dir / "training_report.md"
    with open(report_file, 'w') as f:
        f.write("# CLV Prediction Training Report\n\n")
        f.write(f"Training completed on {len(trained_models)} models\n\n")
        
        f.write("## Model Performance Summary\n\n")
        f.write(leaderboard.to_markdown(index=False))
        f.write("\n\n")
        
        f.write("## Best Performing Model\n\n")
        best_model = leaderboard.iloc[0]
        f.write(f"**Model**: {best_model['model']}\n")
        f.write(f"**MAE**: ${best_model['mae']:.2f}\n")
        f.write(f"**R²**: {best_model['r2']:.3f}\n")
        f.write(f"**Gini Coefficient**: {best_model['gini_coefficient']:.3f}\n")
        f.write(f"**Overall Rank**: {best_model['overall_rank']:.1f}\n\n")
        
        f.write("## Files Generated\n\n")
        f.write("- `leaderboard.csv`: Model performance comparison\n")
        f.write("- `results/`: Detailed evaluation metrics\n")
        f.write("- `visualizations/`: Performance plots and charts\n")
        if args.save_models:
            f.write("- `models/`: Trained model files\n")
    
    logger.info("Training pipeline completed successfully!")
    logger.info(f"Results saved to: {output_dir}")
    logger.info(f"Best model: {leaderboard.iloc[0]['model']}")
    logger.info(f"Best MAE: ${leaderboard.iloc[0]['mae']:.2f}")


if __name__ == "__main__":
    main()
