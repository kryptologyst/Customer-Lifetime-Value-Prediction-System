"""
Streamlit demo application for Customer Lifetime Value prediction.

This application provides an interactive interface for CLV prediction,
customer segmentation, and model analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.pipeline import CLVDataPipeline
from models.clv_models import create_model
from eval.evaluator import CLVEvaluator
from eval.explainer import CLVExplainer

# Page configuration
st.set_page_config(
    page_title="Customer Lifetime Value Prediction",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        margin: 0.5rem 0;
    }
    .success-message {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 0.75rem;
        border-radius: 4px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">Customer Lifetime Value Prediction</h1>', unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer">
    <h4>⚠️ IMPORTANT DISCLAIMER</h4>
    <p><strong>This is an experimental research and educational tool.</strong></p>
    <ul>
        <li>This application is for research and educational purposes only</li>
        <li>Do not use predictions for automated business decisions without human review</li>
        <li>All predictions should be validated by domain experts</li>
        <li>This tool does not provide financial or business advice</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Select Page",
    ["Data Overview", "Model Training", "Predictions", "Analysis", "About"]
)

# Initialize session state
if 'data_pipeline' not in st.session_state:
    st.session_state.data_pipeline = None
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'evaluations' not in st.session_state:
    st.session_state.evaluations = {}
if 'explanations' not in st.session_state:
    st.session_state.explanations = {}

# Data Overview Page
if page == "Data Overview":
    st.header("📊 Data Overview")
    
    st.markdown("""
    This page provides an overview of the customer data used for CLV prediction.
    You can generate synthetic data or upload your own dataset.
    """)
    
    # Data generation options
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Generate Synthetic Data")
        n_customers = st.slider("Number of Customers", 1000, 10000, 5000)
        generate_data = st.button("Generate Synthetic Data")
        
        if generate_data:
            with st.spinner("Generating synthetic data..."):
                try:
                    pipeline = CLVDataPipeline()
                    data = pipeline.generate_synthetic_data()
                    processed_data = pipeline.preprocess_data(data)
                    features = pipeline.engineer_features(processed_data)
                    
                    st.session_state.data_pipeline = pipeline
                    st.session_state.features = features
                    st.session_state.processed_data = processed_data
                    
                    st.success(f"Generated data for {len(features)} customers!")
                except Exception as e:
                    st.error(f"Error generating data: {e}")
    
    with col2:
        st.subheader("Upload Your Data")
        uploaded_files = st.file_uploader(
            "Upload CSV files",
            type=['csv'],
            accept_multiple_files=True,
            help="Upload transactions.csv, customers.csv, and catalog.csv"
        )
        
        if uploaded_files:
            st.info("File upload functionality would be implemented here")
    
    # Display data if available
    if 'features' in st.session_state:
        st.subheader("📈 Data Summary")
        
        features = st.session_state.features
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Customers", len(features))
        
        with col2:
            st.metric("Avg CLV", f"${features['clv'].mean():.2f}")
        
        with col3:
            st.metric("Avg Frequency", f"{features['frequency'].mean():.1f}")
        
        with col4:
            st.metric("Avg Recency (days)", f"{features['recency'].mean():.1f}")
        
        # Data distribution plots
        st.subheader("📊 Data Distributions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(features, x='clv', title='CLV Distribution')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.histogram(features, x='frequency', title='Purchase Frequency Distribution')
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature correlations
        st.subheader("🔗 Feature Correlations")
        
        numeric_features = features.select_dtypes(include=[np.number]).columns
        corr_matrix = features[numeric_features].corr()
        
        fig = px.imshow(
            corr_matrix,
            title="Feature Correlation Matrix",
            color_continuous_scale="RdBu",
            aspect="auto"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Data table
        st.subheader("📋 Sample Data")
        st.dataframe(features.head(100))

# Model Training Page
elif page == "Model Training":
    st.header("🤖 Model Training")
    
    if 'features' not in st.session_state:
        st.warning("Please generate or upload data first in the Data Overview page.")
        st.stop()
    
    features = st.session_state.features
    
    st.markdown("""
    Train different CLV prediction models and compare their performance.
    """)
    
    # Model selection
    st.subheader("Select Models to Train")
    
    col1, col2 = st.columns(2)
    
    with col1:
        train_linear = st.checkbox("Linear Regression", value=True)
        train_gbm = st.checkbox("Gradient Boosting", value=True)
    
    with col2:
        train_xgb = st.checkbox("XGBoost", value=True)
        train_lgb = st.checkbox("LightGBM", value=True)
    
    # Training parameters
    st.subheader("Training Parameters")
    
    col1, col2 = st.columns(2)
    
    with col1:
        test_size = st.slider("Test Size", 0.1, 0.4, 0.2)
        cv_folds = st.slider("Cross-Validation Folds", 3, 10, 5)
    
    with col2:
        random_seed = st.number_input("Random Seed", value=42, min_value=0)
        n_estimators = st.slider("Number of Estimators", 50, 200, 100)
    
    # Train models
    if st.button("Train Models"):
        with st.spinner("Training models..."):
            try:
                # Prepare data
                pipeline = st.session_state.data_pipeline
                train_features, test_features = pipeline.create_train_test_split(features, test_size)
                
                # Prepare features and target
                feature_cols = [col for col in train_features.columns if col not in ['customer_id', 'clv', 'clv_quartile']]
                X_train = train_features[feature_cols]
                y_train = train_features['clv']
                X_test = test_features[feature_cols]
                y_test = test_features['clv']
                
                # Initialize evaluator
                config = {'cv_folds': cv_folds}
                evaluator = CLVEvaluator(config)
                
                # Train selected models
                models_to_train = []
                if train_linear:
                    models_to_train.append(('Linear Regression', 'linear_regression'))
                if train_gbm:
                    models_to_train.append(('Gradient Boosting', 'gradient_boosting'))
                if train_xgb:
                    models_to_train.append(('XGBoost', 'xgboost'))
                if train_lgb:
                    models_to_train.append(('LightGBM', 'lightgbm'))
                
                for model_name, model_type in models_to_train:
                    with st.spinner(f"Training {model_name}..."):
                        # Create model
                        model_config = {'n_estimators': n_estimators}
                        model = create_model(model_type, model_config)
                        
                        # Train model
                        model.fit(X_train, y_train)
                        
                        # Evaluate model
                        evaluation = evaluator.evaluate_model(
                            model, X_train, y_train, X_test, y_test, model_name
                        )
                        
                        # Store results
                        st.session_state.models[model_name] = model
                        st.session_state.evaluations[model_name] = evaluation
                
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                st.session_state.feature_cols = feature_cols
                
                st.success("All models trained successfully!")
                
            except Exception as e:
                st.error(f"Error training models: {e}")
    
    # Display results if models are trained
    if st.session_state.evaluations:
        st.subheader("📊 Model Performance")
        
        # Create leaderboard
        leaderboard = evaluator.create_leaderboard()
        
        # Display leaderboard
        st.dataframe(leaderboard.round(3))
        
        # Performance comparison chart
        st.subheader("📈 Performance Comparison")
        
        metrics_to_plot = ['mae', 'r2', 'gini_coefficient']
        
        fig = make_subplots(
            rows=1, cols=len(metrics_to_plot),
            subplot_titles=[metric.upper() for metric in metrics_to_plot]
        )
        
        for i, metric in enumerate(metrics_to_plot):
            fig.add_trace(
                go.Bar(
                    x=leaderboard['model'],
                    y=leaderboard[metric],
                    name=metric,
                    showlegend=False
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(height=400, title_text="Model Performance Comparison")
        st.plotly_chart(fig, use_container_width=True)

# Predictions Page
elif page == "Predictions":
    st.header("🔮 CLV Predictions")
    
    if 'models' not in st.session_state or not st.session_state.models:
        st.warning("Please train models first in the Model Training page.")
        st.stop()
    
    st.markdown("""
    Make CLV predictions for individual customers or customer segments.
    """)
    
    # Prediction options
    prediction_type = st.radio(
        "Prediction Type",
        ["Individual Customer", "Customer Segment", "Batch Prediction"]
    )
    
    if prediction_type == "Individual Customer":
        st.subheader("👤 Individual Customer Prediction")
        
        # Customer input form
        col1, col2 = st.columns(2)
        
        with col1:
            recency = st.number_input("Recency (days)", min_value=0, value=30)
            frequency = st.number_input("Purchase Frequency", min_value=1, value=10)
        
        with col2:
            total_amount = st.number_input("Total Amount Spent", min_value=0.0, value=500.0)
            avg_amount = st.number_input("Average Amount per Purchase", min_value=0.0, value=50.0)
        
        # Additional features
        col1, col2 = st.columns(2)
        
        with col1:
            avg_purchase_interval = st.number_input("Avg Purchase Interval (days)", min_value=0, value=14)
            purchase_velocity = st.number_input("Purchase Velocity", min_value=0.0, value=0.5)
        
        with col2:
            days_since_first = st.number_input("Days Since First Purchase", min_value=0, value=365)
            amount_std = st.number_input("Amount Standard Deviation", min_value=0.0, value=100.0)
        
        # Make prediction
        if st.button("Predict CLV"):
            # Create customer data
            customer_data = pd.DataFrame({
                'recency': [recency],
                'frequency': [frequency],
                'total_amount': [total_amount],
                'avg_amount': [avg_amount],
                'avg_purchase_interval': [avg_purchase_interval],
                'purchase_velocity': [purchase_velocity],
                'days_since_first_purchase': [days_since_first],
                'amount_std': [amount_std]
            })
            
            # Make predictions with all models
            predictions = {}
            for model_name, model in st.session_state.models.items():
                pred = model.predict(customer_data)[0]
                predictions[model_name] = pred
            
            # Display predictions
            st.subheader("🎯 CLV Predictions")
            
            col1, col2, col3, col4 = st.columns(4)
            cols = [col1, col2, col3, col4]
            
            for i, (model_name, pred) in enumerate(predictions.items()):
                if i < len(cols):
                    with cols[i]:
                        st.metric(f"{model_name} CLV", f"${pred:.2f}")
            
            # Prediction comparison chart
            fig = px.bar(
                x=list(predictions.keys()),
                y=list(predictions.values()),
                title="CLV Predictions by Model",
                labels={'x': 'Model', 'y': 'Predicted CLV ($)'}
            )
            st.plotly_chart(fig, use_container_width=True)
    
    elif prediction_type == "Customer Segment":
        st.subheader("👥 Customer Segment Prediction")
        
        # Segment definition
        col1, col2 = st.columns(2)
        
        with col1:
            segment_name = st.text_input("Segment Name", "High Value Customers")
            recency_threshold = st.number_input("Recency Threshold (days)", min_value=0, value=30)
        
        with col2:
            frequency_threshold = st.number_input("Frequency Threshold", min_value=1, value=10)
            amount_threshold = st.number_input("Amount Threshold ($)", min_value=0.0, value=500.0)
        
        if st.button("Analyze Segment"):
            # Filter customers based on criteria
            features = st.session_state.features
            segment_mask = (
                (features['recency'] <= recency_threshold) &
                (features['frequency'] >= frequency_threshold) &
                (features['total_amount'] >= amount_threshold)
            )
            
            segment_customers = features[segment_mask]
            
            if len(segment_customers) > 0:
                st.success(f"Found {len(segment_customers)} customers in segment")
                
                # Segment statistics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Segment Size", len(segment_customers))
                
                with col2:
                    st.metric("Avg CLV", f"${segment_customers['clv'].mean():.2f}")
                
                with col3:
                    st.metric("Avg Frequency", f"{segment_customers['frequency'].mean():.1f}")
                
                with col4:
                    st.metric("Avg Recency", f"{segment_customers['recency'].mean():.1f}")
                
                # Segment distribution
                fig = px.histogram(
                    segment_customers,
                    x='clv',
                    title=f'CLV Distribution: {segment_name}'
                )
                st.plotly_chart(fig, use_container_width=True)
                
            else:
                st.warning("No customers found matching the criteria")

# Analysis Page
elif page == "Analysis":
    st.header("🔍 Model Analysis")
    
    if 'evaluations' not in st.session_state or not st.session_state.evaluations:
        st.warning("Please train models first in the Model Training page.")
        st.stop()
    
    st.markdown("""
    Analyze model performance, feature importance, and generate explanations.
    """)
    
    # Model selection for analysis
    selected_model = st.selectbox(
        "Select Model for Analysis",
        list(st.session_state.evaluations.keys())
    )
    
    if selected_model:
        evaluation = st.session_state.evaluations[selected_model]
        
        # Performance metrics
        st.subheader("📊 Performance Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("MAE", f"${evaluation['ml_metrics']['mae']:.2f}")
            st.metric("RMSE", f"${evaluation['ml_metrics']['rmse']:.2f}")
            st.metric("R²", f"{evaluation['ml_metrics']['r2']:.3f}")
        
        with col2:
            st.metric("MAPE", f"{evaluation['ml_metrics']['mape']:.1f}%")
            st.metric("SMAPE", f"{evaluation['ml_metrics']['smape']:.1f}%")
            st.metric("Gini Coefficient", f"{evaluation['business_metrics']['gini_coefficient']:.3f}")
        
        # Feature importance
        if hasattr(st.session_state.models[selected_model], 'get_feature_importance'):
            st.subheader("🎯 Feature Importance")
            
            importance_df = st.session_state.models[selected_model].get_feature_importance()
            
            fig = px.bar(
                importance_df.head(10),
                x='importance',
                y='feature',
                orientation='h',
                title=f'Top 10 Most Important Features: {selected_model}'
            )
            fig.update_layout(yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Prediction vs Actual
        st.subheader("📈 Prediction vs Actual")
        
        y_test = st.session_state.y_test
        y_pred = evaluation['predictions']['test']
        
        fig = px.scatter(
            x=y_test,
            y=y_pred,
            title=f'Predicted vs Actual CLV: {selected_model}',
            labels={'x': 'Actual CLV', 'y': 'Predicted CLV'}
        )
        
        # Add perfect prediction line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(dash='dash', color='red')
        ))
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Residuals analysis
        st.subheader("📊 Residuals Analysis")
        
        residuals = y_test - y_pred
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(
                x=residuals,
                title='Residuals Distribution',
                labels={'x': 'Residuals', 'y': 'Frequency'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.scatter(
                x=y_pred,
                y=residuals,
                title='Residuals vs Predicted Values',
                labels={'x': 'Predicted CLV', 'y': 'Residuals'}
            )
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)

# About Page
elif page == "About":
    st.header("ℹ️ About This Application")
    
    st.markdown("""
    ## Customer Lifetime Value Prediction System
    
    This application demonstrates advanced techniques for predicting Customer Lifetime Value (CLV)
    using machine learning models and business analytics.
    
    ### Features
    
    - **Multiple Models**: Linear Regression, Gradient Boosting, XGBoost, LightGBM
    - **Comprehensive Evaluation**: ML metrics, business KPIs, and model comparison
    - **Feature Engineering**: RFM analysis, temporal features, and customer segmentation
    - **Interactive Interface**: Easy-to-use Streamlit interface for analysis
    - **Explainability**: Feature importance and model explanations
    
    ### Use Cases
    
    - Customer segmentation and targeting
    - Marketing budget allocation
    - Customer acquisition strategy
    - Retention program optimization
    - Revenue forecasting
    
    ### Technical Stack
    
    - **Python 3.10+**: Modern Python with type hints
    - **Scikit-learn**: Machine learning algorithms
    - **XGBoost/LightGBM**: Advanced gradient boosting
    - **Streamlit**: Interactive web interface
    - **Plotly**: Interactive visualizations
    - **Pandas/NumPy**: Data manipulation and analysis
    
    ### Disclaimer
    
    This application is for research and educational purposes only. 
    Do not use predictions for automated business decisions without human review.
    """)
    
    st.subheader("🔧 Technical Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Data Pipeline**
        - Synthetic data generation
        - RFM feature engineering
        - Temporal feature extraction
        - Customer segmentation
        """)
    
    with col2:
        st.markdown("""
        **Model Evaluation**
        - Cross-validation
        - Business metrics (Gini, Lift)
        - Uncertainty quantification
        - Feature importance analysis
        """)
    
    st.subheader("📚 References")
    
    st.markdown("""
    - Fader, P. S., Hardie, B. G., & Lee, K. L. (2005). "Counting your customers" the easy way: An alternative to the Pareto/NBD model
    - Gupta, S., Hanssens, D., Hardie, B., Kahn, W., Kumar, V., Lin, N., ... & Zhang, J. (2006). Modeling customer lifetime value
    - Kumar, V., & Reinartz, W. (2016). Creating enduring customer value
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Customer Lifetime Value Prediction System | Research & Educational Tool</p>
    <p><strong>⚠️ Do not use for automated business decisions without human review</strong></p>
</div>
""", unsafe_allow_html=True)
