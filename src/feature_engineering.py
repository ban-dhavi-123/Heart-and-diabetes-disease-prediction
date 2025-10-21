"""
Feature Engineering Module
Creates new features and performs feature selection
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
import logging
from typing import Tuple, List

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Handles feature engineering and selection"""
    
    def __init__(self, disease_type: str):
        """
        Initialize feature engineer
        
        Args:
            disease_type: 'heart' or 'diabetes'
        """
        self.disease_type = disease_type
        self.selected_features = None
        
    def create_heart_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional features for heart disease dataset
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with new features
        """
        df_new = df.copy()
        
        # Age groups
        df_new['age_group'] = pd.cut(df_new['age'], bins=[0, 40, 55, 70, 100], 
                                     labels=[0, 1, 2, 3])
        df_new['age_group'] = df_new['age_group'].astype(int)
        
        # Cholesterol ratio (if thalach and chol exist)
        if 'chol' in df_new.columns and 'thalach' in df_new.columns:
            df_new['chol_thalach_ratio'] = df_new['chol'] / (df_new['thalach'] + 1)
        
        # Blood pressure category
        if 'trestbps' in df_new.columns:
            df_new['bp_category'] = pd.cut(df_new['trestbps'], 
                                          bins=[0, 120, 140, 160, 300],
                                          labels=[0, 1, 2, 3])
            df_new['bp_category'] = df_new['bp_category'].astype(int)
        
        # Heart rate reserve (max heart rate - resting heart rate approximation)
        if 'thalach' in df_new.columns and 'age' in df_new.columns:
            max_hr_theoretical = 220 - df_new['age']
            df_new['hr_reserve'] = df_new['thalach'] / max_hr_theoretical
        
        # Risk score combination
        if 'oldpeak' in df_new.columns and 'exang' in df_new.columns:
            df_new['exercise_risk'] = df_new['oldpeak'] * (df_new['exang'] + 1)
        
        # Cholesterol category
        if 'chol' in df_new.columns:
            df_new['chol_category'] = pd.cut(df_new['chol'],
                                            bins=[0, 200, 240, 1000],
                                            labels=[0, 1, 2])
            df_new['chol_category'] = df_new['chol_category'].astype(int)
        
        logger.info(f"Created {len(df_new.columns) - len(df.columns)} new features for heart disease")
        return df_new
    
    def create_diabetes_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional features for diabetes dataset
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with new features
        """
        df_new = df.copy()
        
        # BMI categories
        if 'BMI' in df_new.columns:
            df_new['bmi_category'] = pd.cut(df_new['BMI'],
                                           bins=[0, 18.5, 25, 30, 100],
                                           labels=[0, 1, 2, 3])
            df_new['bmi_category'] = df_new['bmi_category'].astype(int)
        
        # Age groups
        if 'Age' in df_new.columns:
            df_new['age_group'] = pd.cut(df_new['Age'],
                                        bins=[0, 30, 45, 60, 100],
                                        labels=[0, 1, 2, 3])
            df_new['age_group'] = df_new['age_group'].astype(int)
        
        # Glucose category
        if 'Glucose' in df_new.columns:
            df_new['glucose_category'] = pd.cut(df_new['Glucose'],
                                               bins=[0, 100, 125, 200],
                                               labels=[0, 1, 2])
            df_new['glucose_category'] = df_new['glucose_category'].astype(int)
        
        # Blood pressure category
        if 'BloodPressure' in df_new.columns:
            df_new['bp_category'] = pd.cut(df_new['BloodPressure'],
                                          bins=[0, 80, 90, 200],
                                          labels=[0, 1, 2])
            df_new['bp_category'] = df_new['bp_category'].astype(int)
        
        # Insulin resistance indicator
        if 'Glucose' in df_new.columns and 'Insulin' in df_new.columns:
            df_new['insulin_glucose_ratio'] = df_new['Insulin'] / (df_new['Glucose'] + 1)
        
        # BMI-Age interaction
        if 'BMI' in df_new.columns and 'Age' in df_new.columns:
            df_new['bmi_age_interaction'] = df_new['BMI'] * df_new['Age'] / 100
        
        # Pregnancy risk (for women)
        if 'Pregnancies' in df_new.columns and 'Age' in df_new.columns:
            df_new['pregnancy_rate'] = df_new['Pregnancies'] / (df_new['Age'] + 1)
        
        # Metabolic score
        if all(col in df_new.columns for col in ['Glucose', 'BMI', 'Age']):
            df_new['metabolic_score'] = (df_new['Glucose'] / 100) * (df_new['BMI'] / 25) * (df_new['Age'] / 50)
        
        logger.info(f"Created {len(df_new.columns) - len(df.columns)} new features for diabetes")
        return df_new
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features based on disease type
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        if self.disease_type == 'heart':
            return self.create_heart_features(df)
        else:
            return self.create_diabetes_features(df)
    
    def select_features_kbest(self, X: pd.DataFrame, y: pd.Series, 
                             k: int = 10) -> Tuple[pd.DataFrame, List[str]]:
        """
        Select top K features using SelectKBest
        
        Args:
            X: Features DataFrame
            y: Target variable
            k: Number of features to select
            
        Returns:
            Selected features DataFrame and feature names
        """
        selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        X_selected = selector.fit_transform(X, y)
        
        # Get selected feature names
        selected_indices = selector.get_support(indices=True)
        selected_features = X.columns[selected_indices].tolist()
        
        logger.info(f"SelectKBest: Selected {len(selected_features)} features")
        logger.info(f"Selected features: {selected_features}")
        
        return pd.DataFrame(X_selected, columns=selected_features), selected_features
    
    def select_features_rfe(self, X: pd.DataFrame, y: pd.Series, 
                           n_features: int = 10) -> Tuple[pd.DataFrame, List[str]]:
        """
        Select features using Recursive Feature Elimination
        
        Args:
            X: Features DataFrame
            y: Target variable
            n_features: Number of features to select
            
        Returns:
            Selected features DataFrame and feature names
        """
        estimator = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        selector = RFE(estimator, n_features_to_select=min(n_features, X.shape[1]), step=1)
        
        X_selected = selector.fit_transform(X, y)
        
        # Get selected feature names
        selected_features = X.columns[selector.support_].tolist()
        
        logger.info(f"RFE: Selected {len(selected_features)} features")
        logger.info(f"Selected features: {selected_features}")
        
        return pd.DataFrame(X_selected, columns=selected_features), selected_features
    
    def get_feature_importance(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Get feature importance using Random Forest
        
        Args:
            X: Features DataFrame
            y: Target variable
            
        Returns:
            DataFrame with feature importance scores
        """
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info("Feature importance calculated")
        return importance_df
    
    def engineer_and_select(self, df: pd.DataFrame, target_col: str,
                           method: str = 'importance', n_features: int = None) -> dict:
        """
        Complete feature engineering and selection pipeline
        
        Args:
            df: Input DataFrame
            target_col: Name of target column
            method: Selection method ('kbest', 'rfe', 'importance', or 'all')
            n_features: Number of features to select (None = use all)
            
        Returns:
            Dictionary with engineered data and metadata
        """
        logger.info(f"Starting feature engineering for {self.disease_type}")
        
        # Create new features
        df_engineered = self.create_features(df)
        
        # Separate features and target
        X = df_engineered.drop(columns=[target_col])
        y = df_engineered[target_col]
        
        # Get feature importance
        importance_df = self.get_feature_importance(X, y)
        
        # Feature selection
        if method == 'all' or n_features is None:
            X_selected = X
            selected_features = X.columns.tolist()
        elif method == 'kbest':
            X_selected, selected_features = self.select_features_kbest(X, y, n_features)
        elif method == 'rfe':
            X_selected, selected_features = self.select_features_rfe(X, y, n_features)
        elif method == 'importance':
            # Select top N features by importance
            top_features = importance_df.head(n_features)['feature'].tolist()
            X_selected = X[top_features]
            selected_features = top_features
        else:
            X_selected = X
            selected_features = X.columns.tolist()
        
        self.selected_features = selected_features
        
        result = {
            'X': X_selected,
            'y': y,
            'feature_names': selected_features,
            'importance': importance_df,
            'original_features': X.columns.tolist(),
            'engineered_df': df_engineered
        }
        
        logger.info(f"Feature engineering completed. Final features: {len(selected_features)}")
        return result


if __name__ == "__main__":
    # Test feature engineering
    from data_loader import DataLoader
    
    loader = DataLoader()
    
    # Test heart disease
    print("\n=== Testing Heart Disease Feature Engineering ===")
    heart_df = loader.load_heart_data()
    heart_engineer = FeatureEngineer('heart')
    heart_result = heart_engineer.engineer_and_select(heart_df, 'target', method='importance', n_features=15)
    print(f"Original features: {len(heart_result['original_features'])}")
    print(f"Selected features: {len(heart_result['feature_names'])}")
    print("\nTop 10 Important Features:")
    print(heart_result['importance'].head(10))
    
    # Test diabetes
    print("\n=== Testing Diabetes Feature Engineering ===")
    diabetes_df = loader.load_diabetes_data()
    diabetes_engineer = FeatureEngineer('diabetes')
    diabetes_result = diabetes_engineer.engineer_and_select(diabetes_df, 'Outcome', method='importance', n_features=15)
    print(f"Original features: {len(diabetes_result['original_features'])}")
    print(f"Selected features: {len(diabetes_result['feature_names'])}")
    print("\nTop 10 Important Features:")
    print(diabetes_result['importance'].head(10))
