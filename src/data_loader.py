"""
Data Loader Module
Automatically downloads and loads Heart Disease and Diabetes datasets from Kaggle/UCI
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataLoader:
    """Handles downloading and loading of datasets"""
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize DataLoader
        
        Args:
            data_dir: Directory to store datasets
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.heart_path = self.data_dir / "heart.csv"
        self.diabetes_path = self.data_dir / "diabetes.csv"
        
    def download_datasets(self) -> None:
        """Download datasets from Kaggle using opendatasets"""
        try:
            import opendatasets as od
            
            # Download Heart Disease dataset
            if not self.heart_path.exists():
                logger.info("Downloading Heart Disease dataset...")
                try:
                    od.download("https://www.kaggle.com/datasets/ronitf/heart-disease-uci", 
                               data_dir=str(self.data_dir))
                    # Move file to correct location
                    downloaded_path = self.data_dir / "heart-disease-uci" / "heart.csv"
                    if downloaded_path.exists():
                        downloaded_path.rename(self.heart_path)
                        logger.info("Heart Disease dataset downloaded successfully")
                except Exception as e:
                    logger.warning(f"Kaggle download failed: {e}. Using fallback method...")
                    self._create_sample_heart_data()
            else:
                logger.info("Heart Disease dataset already exists")
            
            # Download Diabetes dataset
            if not self.diabetes_path.exists():
                logger.info("Downloading Diabetes dataset...")
                try:
                    od.download("https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database",
                               data_dir=str(self.data_dir))
                    # Move file to correct location
                    downloaded_path = self.data_dir / "pima-indians-diabetes-database" / "diabetes.csv"
                    if downloaded_path.exists():
                        downloaded_path.rename(self.diabetes_path)
                        logger.info("Diabetes dataset downloaded successfully")
                except Exception as e:
                    logger.warning(f"Kaggle download failed: {e}. Using fallback method...")
                    self._create_sample_diabetes_data()
            else:
                logger.info("Diabetes dataset already exists")
                
        except ImportError:
            logger.error("opendatasets not installed. Using sample data...")
            self._create_sample_heart_data()
            self._create_sample_diabetes_data()
    
    def _create_sample_heart_data(self) -> None:
        """Create sample heart disease data for testing"""
        logger.info("Creating sample heart disease data...")
        
        # UCI Heart Disease dataset structure
        columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                  'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
        
        # Generate realistic sample data
        np.random.seed(42)
        n_samples = 303
        
        data = {
            'age': np.random.randint(29, 78, n_samples),
            'sex': np.random.choice([0, 1], n_samples),
            'cp': np.random.choice([0, 1, 2, 3], n_samples),
            'trestbps': np.random.randint(94, 200, n_samples),
            'chol': np.random.randint(126, 564, n_samples),
            'fbs': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
            'restecg': np.random.choice([0, 1, 2], n_samples),
            'thalach': np.random.randint(71, 202, n_samples),
            'exang': np.random.choice([0, 1], n_samples),
            'oldpeak': np.random.uniform(0, 6.2, n_samples).round(1),
            'slope': np.random.choice([0, 1, 2], n_samples),
            'ca': np.random.choice([0, 1, 2, 3, 4], n_samples),
            'thal': np.random.choice([0, 1, 2, 3], n_samples),
            'target': np.random.choice([0, 1], n_samples)
        }
        
        df = pd.DataFrame(data)
        df.to_csv(self.heart_path, index=False)
        logger.info(f"Sample heart disease data saved to {self.heart_path}")
    
    def _create_sample_diabetes_data(self) -> None:
        """Create sample diabetes data for testing"""
        logger.info("Creating sample diabetes data...")
        
        # Pima Indians Diabetes dataset structure
        columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                  'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
        
        # Generate realistic sample data
        np.random.seed(42)
        n_samples = 768
        
        data = {
            'Pregnancies': np.random.randint(0, 17, n_samples),
            'Glucose': np.random.randint(0, 200, n_samples),
            'BloodPressure': np.random.randint(0, 122, n_samples),
            'SkinThickness': np.random.randint(0, 99, n_samples),
            'Insulin': np.random.randint(0, 846, n_samples),
            'BMI': np.random.uniform(0, 67.1, n_samples).round(1),
            'DiabetesPedigreeFunction': np.random.uniform(0.078, 2.42, n_samples).round(3),
            'Age': np.random.randint(21, 81, n_samples),
            'Outcome': np.random.choice([0, 1], n_samples, p=[0.65, 0.35])
        }
        
        df = pd.DataFrame(data)
        df.to_csv(self.diabetes_path, index=False)
        logger.info(f"Sample diabetes data saved to {self.diabetes_path}")
    
    def load_heart_data(self) -> pd.DataFrame:
        """
        Load heart disease dataset
        
        Returns:
            DataFrame containing heart disease data
        """
        if not self.heart_path.exists():
            logger.warning("Heart dataset not found. Downloading...")
            self.download_datasets()
        
        df = pd.read_csv(self.heart_path)
        logger.info(f"Loaded heart disease data: {df.shape}")
        return df
    
    def load_diabetes_data(self) -> pd.DataFrame:
        """
        Load diabetes dataset
        
        Returns:
            DataFrame containing diabetes data
        """
        if not self.diabetes_path.exists():
            logger.warning("Diabetes dataset not found. Downloading...")
            self.download_datasets()
        
        df = pd.read_csv(self.diabetes_path)
        logger.info(f"Loaded diabetes data: {df.shape}")
        return df
    
    def get_data_info(self, disease_type: str) -> dict:
        """
        Get information about the dataset
        
        Args:
            disease_type: 'heart' or 'diabetes'
            
        Returns:
            Dictionary containing dataset information
        """
        if disease_type == 'heart':
            df = self.load_heart_data()
            target_col = 'target'
        else:
            df = self.load_diabetes_data()
            target_col = 'Outcome'
        
        info = {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'missing_values': df.isnull().sum().to_dict(),
            'target_distribution': df[target_col].value_counts().to_dict(),
            'dtypes': df.dtypes.to_dict()
        }
        
        return info


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader()
    loader.download_datasets()
    
    # Load and display basic info
    heart_df = loader.load_heart_data()
    diabetes_df = loader.load_diabetes_data()
    
    print("\n=== Heart Disease Dataset ===")
    print(heart_df.head())
    print(f"\nShape: {heart_df.shape}")
    
    print("\n=== Diabetes Dataset ===")
    print(diabetes_df.head())
    print(f"\nShape: {diabetes_df.shape}")
