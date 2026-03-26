"""
Data pipeline for Customer Lifetime Value prediction.

This module handles data loading, preprocessing, and feature engineering
for CLV prediction models.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from pathlib import Path
import yaml
from omegaconf import OmegaConf

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CLVDataPipeline:
    """
    Data pipeline for Customer Lifetime Value prediction.
    
    Handles data loading, preprocessing, and feature engineering for CLV models.
    """
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Initialize the data pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = OmegaConf.load(config_path)
        self.set_random_seeds()
        
    def set_random_seeds(self) -> None:
        """Set random seeds for reproducibility."""
        np.random.seed(self.config.random_seed)
        
    def generate_synthetic_data(self) -> Dict[str, pd.DataFrame]:
        """
        Generate synthetic transaction and customer data for demonstration.
        
        Returns:
            Dictionary containing transactions, customers, and catalog DataFrames
        """
        logger.info("Generating synthetic data...")
        
        n_customers = self.config.data.synthetic.n_customers
        start_date = pd.to_datetime(self.config.data.synthetic.start_date)
        end_date = pd.to_datetime(self.config.data.synthetic.end_date)
        
        # Generate customer base
        customers = self._generate_customers(n_customers, start_date)
        
        # Generate transactions
        transactions = self._generate_transactions(customers, start_date, end_date)
        
        # Generate catalog
        catalog = self._generate_catalog()
        
        logger.info(f"Generated {len(customers)} customers and {len(transactions)} transactions")
        
        return {
            'transactions': transactions,
            'customers': customers,
            'catalog': catalog
        }
    
    def _generate_customers(self, n_customers: int, start_date: pd.Timestamp) -> pd.DataFrame:
        """Generate synthetic customer data."""
        np.random.seed(self.config.random_seed)
        
        customers = pd.DataFrame({
            'customer_id': range(1, n_customers + 1),
            'cohort_date': np.random.choice(
                pd.date_range(start_date, start_date + timedelta(days=365), freq='D'),
                n_customers
            ),
            'channel': np.random.choice(['organic', 'paid', 'referral', 'social'], n_customers),
            'region': np.random.choice(['North', 'South', 'East', 'West'], n_customers),
            'age_group': np.random.choice(['18-25', '26-35', '36-45', '46-55', '55+'], n_customers),
            'income_segment': np.random.choice(['low', 'medium', 'high'], n_customers)
        })
        
        return customers
    
    def _generate_transactions(self, customers: pd.DataFrame, 
                             start_date: pd.Timestamp, 
                             end_date: pd.Timestamp) -> pd.DataFrame:
        """Generate synthetic transaction data."""
        np.random.seed(self.config.random_seed + 1)
        
        transactions = []
        
        for _, customer in customers.iterrows():
            # Customer behavior parameters
            purchase_frequency = np.random.gamma(2, 7)  # Average every 14 days
            avg_order_value = np.random.lognormal(4, 1)  # Average ~$55
            churn_probability = np.random.beta(2, 8)  # Low churn rate
            
            current_date = customer['cohort_date']
            
            while current_date <= end_date:
                # Check if customer churned
                if np.random.random() < churn_probability:
                    break
                
                # Generate transaction
                days_to_next = np.random.exponential(purchase_frequency)
                current_date += timedelta(days=int(days_to_next))
                
                if current_date <= end_date:
                    transaction_value = np.random.lognormal(np.log(avg_order_value), 0.5)
                    
                    transactions.append({
                        'transaction_id': len(transactions) + 1,
                        'customer_id': customer['customer_id'],
                        'timestamp': current_date,
                        'amount': round(transaction_value, 2),
                        'quantity': np.random.poisson(2) + 1,
                        'product_id': np.random.randint(1, 101),
                        'store_id': np.random.randint(1, 11)
                    })
        
        return pd.DataFrame(transactions)
    
    def _generate_catalog(self) -> pd.DataFrame:
        """Generate synthetic product catalog."""
        np.random.seed(self.config.random_seed + 2)
        
        catalog = pd.DataFrame({
            'product_id': range(1, 101),
            'product_name': [f'Product_{i}' for i in range(1, 101)],
            'category': np.random.choice(['Electronics', 'Clothing', 'Books', 'Home', 'Sports'], 100),
            'subcategory': np.random.choice(['Premium', 'Standard', 'Budget'], 100),
            'cost': np.random.uniform(5, 50, 100),
            'margin': np.random.uniform(0.2, 0.6, 100)
        })
        
        return catalog
    
    def load_real_data(self, data_paths: Dict[str, str]) -> Dict[str, pd.DataFrame]:
        """
        Load real transaction and customer data.
        
        Args:
            data_paths: Dictionary mapping data types to file paths
            
        Returns:
            Dictionary containing loaded DataFrames
        """
        logger.info("Loading real data...")
        
        data = {}
        for data_type, path in data_paths.items():
            if Path(path).exists():
                data[data_type] = pd.read_csv(path)
                logger.info(f"Loaded {len(data[data_type])} records from {path}")
            else:
                logger.warning(f"File not found: {path}")
        
        return data
    
    def preprocess_data(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Preprocess the loaded data.
        
        Args:
            data: Dictionary containing raw DataFrames
            
        Returns:
            Dictionary containing preprocessed DataFrames
        """
        logger.info("Preprocessing data...")
        
        processed_data = {}
        
        # Preprocess transactions
        if 'transactions' in data:
            transactions = data['transactions'].copy()
            transactions['timestamp'] = pd.to_datetime(transactions['timestamp'])
            transactions = transactions.sort_values('timestamp')
            processed_data['transactions'] = transactions
        
        # Preprocess customers
        if 'customers' in data:
            customers = data['customers'].copy()
            customers['cohort_date'] = pd.to_datetime(customers['cohort_date'])
            processed_data['customers'] = customers
        
        # Preprocess catalog
        if 'catalog' in data:
            processed_data['catalog'] = data['catalog'].copy()
        
        return processed_data
    
    def engineer_features(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Engineer features for CLV prediction.
        
        Args:
            data: Dictionary containing preprocessed DataFrames
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Engineering features...")
        
        transactions = data['transactions']
        customers = data['customers']
        
        # Calculate RFM features
        rfm_features = self._calculate_rfm_features(transactions)
        
        # Calculate temporal features
        temporal_features = self._calculate_temporal_features(transactions)
        
        # Calculate customer features
        customer_features = self._calculate_customer_features(transactions, customers)
        
        # Merge all features
        features = rfm_features.merge(temporal_features, on='customer_id', how='left')
        features = features.merge(customer_features, on='customer_id', how='left')
        
        # Calculate target variable (CLV)
        features = self._calculate_clv_target(features, transactions)
        
        logger.info(f"Engineered {len(features.columns)} features for {len(features)} customers")
        
        return features
    
    def _calculate_rfm_features(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Calculate Recency, Frequency, Monetary features."""
        current_date = transactions['timestamp'].max()
        
        rfm = transactions.groupby('customer_id').agg({
            'timestamp': ['max', 'count'],
            'amount': ['sum', 'mean']
        }).reset_index()
        
        rfm.columns = ['customer_id', 'last_purchase', 'frequency', 'total_amount', 'avg_amount']
        rfm['recency'] = (current_date - rfm['last_purchase']).dt.days
        
        return rfm[['customer_id', 'recency', 'frequency', 'total_amount', 'avg_amount']]
    
    def _calculate_temporal_features(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Calculate temporal features."""
        temporal_features = []
        
        for customer_id in transactions['customer_id'].unique():
            customer_transactions = transactions[transactions['customer_id'] == customer_id]
            
            # Purchase intervals
            intervals = customer_transactions['timestamp'].diff().dt.days.dropna()
            
            features = {
                'customer_id': customer_id,
                'avg_purchase_interval': intervals.mean() if len(intervals) > 0 else 0,
                'std_purchase_interval': intervals.std() if len(intervals) > 0 else 0,
                'days_since_first_purchase': (transactions['timestamp'].max() - 
                                             customer_transactions['timestamp'].min()).days,
                'purchase_velocity': len(customer_transactions) / 
                                   max(1, (transactions['timestamp'].max() - 
                                          customer_transactions['timestamp'].min()).days)
            }
            
            temporal_features.append(features)
        
        return pd.DataFrame(temporal_features)
    
    def _calculate_customer_features(self, transactions: pd.DataFrame, 
                                   customers: pd.DataFrame) -> pd.DataFrame:
        """Calculate customer demographic and behavioral features."""
        customer_features = customers.copy()
        
        # Add transaction-based features
        transaction_stats = transactions.groupby('customer_id').agg({
            'amount': ['min', 'max', 'std'],
            'quantity': ['sum', 'mean']
        }).reset_index()
        
        transaction_stats.columns = ['customer_id', 'min_amount', 'max_amount', 
                                   'amount_std', 'total_quantity', 'avg_quantity']
        
        customer_features = customer_features.merge(transaction_stats, on='customer_id', how='left')
        
        return customer_features
    
    def _calculate_clv_target(self, features: pd.DataFrame, 
                            transactions: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate CLV target variable.
        
        For this implementation, we'll use a simplified CLV calculation
        based on historical value and predicted future value.
        """
        # Simple CLV calculation: historical value * growth factor
        features['clv'] = features['total_amount'] * 1.5  # Simplified growth factor
        
        return features
    
    def create_train_test_split(self, features: pd.DataFrame, 
                              test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create train-test split for model training.
        
        Args:
            features: DataFrame with engineered features
            test_size: Proportion of data to use for testing
            
        Returns:
            Tuple of (train_features, test_features)
        """
        np.random.seed(self.config.random_seed)
        
        # Stratified split based on CLV quartiles
        features['clv_quartile'] = pd.qcut(features['clv'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        
        train_features = features.sample(frac=1-test_size, random_state=self.config.random_seed)
        test_features = features.drop(train_features.index)
        
        logger.info(f"Train set: {len(train_features)} customers")
        logger.info(f"Test set: {len(test_features)} customers")
        
        return train_features, test_features


def main():
    """Main function for testing the data pipeline."""
    pipeline = CLVDataPipeline()
    
    # Generate synthetic data
    data = pipeline.generate_synthetic_data()
    
    # Preprocess data
    processed_data = pipeline.preprocess_data(data)
    
    # Engineer features
    features = pipeline.engineer_features(processed_data)
    
    # Create train-test split
    train_features, test_features = pipeline.create_train_test_split(features)
    
    print("Data pipeline completed successfully!")
    print(f"Features shape: {features.shape}")
    print(f"Train shape: {train_features.shape}")
    print(f"Test shape: {test_features.shape}")


if __name__ == "__main__":
    main()
