"""
Data Preprocessing Module
Handles missing values, outliers, scaling, and class balancing
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
import logging
from typing import Tuple, Optional
import joblib
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles all data preprocessing tasks"""
    
    def __init__(self, disease_type: str):
        """
        Initialize preprocessor
        
        Args:
            disease_type: 'heart' or 'diabetes'
        """
        self.disease_type = disease_type
        self.scaler = None
        self.feature_names = None
        
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with handled missing values
        """
        df_clean = df.copy()
        
        if self.disease_type == 'diabetes':
            # In diabetes dataset, 0 values in certain columns are actually missing
            zero_not_accepted = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
            
            for column in zero_not_accepted:
                if column in df_clean.columns:
                    # Replace 0 with NaN
                    df_clean[column] = df_clean[column].replace(0, np.nan)
                    # Fill with median
                    median_val = df_clean[column].median()
                    df_clean[column].fillna(median_val, inplace=True)
                    logger.info(f"Filled {column} missing values with median: {median_val:.2f}")
        
        # Handle any remaining missing values
        if df_clean.isnull().sum().sum() > 0:
            # Numerical columns: fill with median
            num_cols = df_clean.select_dtypes(include=[np.number]).columns
            for col in num_cols:
                if df_clean[col].isnull().sum() > 0:
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
            
            # Categorical columns: fill with mode
            cat_cols = df_clean.select_dtypes(include=['object']).columns
            for col in cat_cols:
                if df_clean[col].isnull().sum() > 0:
                    df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        
        logger.info(f"Missing values handled. Remaining: {df_clean.isnull().sum().sum()}")
        return df_clean
    
    def handle_outliers(self, df: pd.DataFrame, method: str = 'iqr') -> pd.DataFrame:
        """
        Handle outliers using IQR or Z-score method
        
        Args:
            df: Input DataFrame
            method: 'iqr' or 'zscore'
            
        Returns:
            DataFrame with handled outliers
        """
        df_clean = df.copy()
        
        # Get target column name
        target_col = 'target' if self.disease_type == 'heart' else 'Outcome'
        
        # Get numerical columns (excluding target)
        num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in num_cols:
            num_cols.remove(target_col)
        
        if method == 'iqr':
            for col in num_cols:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Cap outliers instead of removing them
                outliers_count = ((df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)).sum()
                if outliers_count > 0:
                    df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
                    logger.info(f"Capped {outliers_count} outliers in {col}")
        
        elif method == 'zscore':
            for col in num_cols:
                z_scores = np.abs((df_clean[col] - df_clean[col].mean()) / df_clean[col].std())
                outliers = z_scores > 3
                outliers_count = outliers.sum()
                if outliers_count > 0:
                    # Replace outliers with median
                    df_clean.loc[outliers, col] = df_clean[col].median()
                    logger.info(f"Replaced {outliers_count} outliers in {col}")
        
        return df_clean
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                      scaler_type: str = 'standard') -> Tuple[np.ndarray, np.ndarray]:
        """
        Scale features using StandardScaler or RobustScaler
        
        Args:
            X_train: Training features
            X_test: Test features
            scaler_type: 'standard' or 'robust'
            
        Returns:
            Scaled training and test features
        """
        if scaler_type == 'standard':
            self.scaler = StandardScaler()
        else:
            self.scaler = RobustScaler()
        
        self.feature_names = X_train.columns.tolist()
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        logger.info(f"Features scaled using {scaler_type} scaler")
        return X_train_scaled, X_test_scaled
    
    def balance_classes(self, X_train: np.ndarray, y_train: np.ndarray, 
                       method: str = 'smote') -> Tuple[np.ndarray, np.ndarray]:
        """
        Balance classes using SMOTE or SMOTETomek
        
        Args:
            X_train: Training features
            y_train: Training labels
            method: 'smote' or 'smotetomek'
            
        Returns:
            Balanced training features and labels
        """
        original_count = len(y_train)
        class_dist = pd.Series(y_train).value_counts().to_dict()
        logger.info(f"Original class distribution: {class_dist}")
        
        if method == 'smote':
            sampler = SMOTE(random_state=42, k_neighbors=5)
        else:
            sampler = SMOTETomek(random_state=42)
        
        X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
        
        new_class_dist = pd.Series(y_resampled).value_counts().to_dict()
        logger.info(f"Balanced class distribution: {new_class_dist}")
        logger.info(f"Samples: {original_count} -> {len(y_resampled)}")
        
        return X_resampled, y_resampled
    
    def prepare_data(self, df: pd.DataFrame, test_size: float = 0.2, 
                    balance: bool = True, scale: bool = True) -> dict:
        """
        Complete preprocessing pipeline
        
        Args:
            df: Input DataFrame
            test_size: Test set size (default 0.2)
            balance: Whether to balance classes
            scale: Whether to scale features
            
        Returns:
            Dictionary containing processed data splits
        """
        logger.info(f"Starting preprocessing for {self.disease_type} dataset")
        
        # Handle missing values
        df_clean = self.handle_missing_values(df)
        
        # Handle outliers
        df_clean = self.handle_outliers(df_clean, method='iqr')
        
        # Separate features and target
        target_col = 'target' if self.disease_type == 'heart' else 'Outcome'
        X = df_clean.drop(columns=[target_col])
        y = df_clean[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        
        # Scale features
        if scale:
            X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        else:
            X_train_scaled, X_test_scaled = X_train.values, X_test.values
        
        # Balance classes (only on training set)
        if balance:
            X_train_balanced, y_train_balanced = self.balance_classes(
                X_train_scaled, y_train.values
            )
        else:
            X_train_balanced, y_train_balanced = X_train_scaled, y_train.values
        
        result = {
            'X_train': X_train_balanced,
            'X_test': X_test_scaled,
            'y_train': y_train_balanced,
            'y_test': y_test.values,
            'feature_names': self.feature_names,
            'scaler': self.scaler,
            'original_X_train': X_train,
            'original_X_test': X_test
        }
        
        logger.info("Preprocessing completed successfully")
        return result
    
    def save_scaler(self, filepath: str) -> None:
        """Save the fitted scaler"""
        if self.scaler is not None:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.scaler, filepath)
            logger.info(f"Scaler saved to {filepath}")
    
    def load_scaler(self, filepath: str) -> None:
        """Load a saved scaler"""
        self.scaler = joblib.load(filepath)
        logger.info(f"Scaler loaded from {filepath}")
    
    def transform_new_data(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform new data using fitted scaler
        
        Args:
            X: New data to transform
            
        Returns:
            Scaled features
        """
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call prepare_data first or load a saved scaler.")
        
        return self.scaler.transform(X)


if __name__ == "__main__":
    # Test preprocessing
    from data_loader import DataLoader
    
    loader = DataLoader()
    
    # Test heart disease preprocessing
    print("\n=== Testing Heart Disease Preprocessing ===")
    heart_df = loader.load_heart_data()
    heart_preprocessor = DataPreprocessor('heart')
    heart_data = heart_preprocessor.prepare_data(heart_df)
    print(f"Heart - Train: {heart_data['X_train'].shape}, Test: {heart_data['X_test'].shape}")
    
    # Test diabetes preprocessing
    print("\n=== Testing Diabetes Preprocessing ===")
    diabetes_df = loader.load_diabetes_data()
    diabetes_preprocessor = DataPreprocessor('diabetes')
    diabetes_data = diabetes_preprocessor.prepare_data(diabetes_df)
    print(f"Diabetes - Train: {diabetes_data['X_train'].shape}, Test: {diabetes_data['X_test'].shape}")
