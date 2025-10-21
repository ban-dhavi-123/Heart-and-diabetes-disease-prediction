"""
Model Training Module
Trains multiple ML models with hyperparameter tuning and ensemble methods
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import xgboost as xgb
import lightgbm as lgb
import optuna
from optuna.samplers import TPESampler
import joblib
import logging
from pathlib import Path
from typing import Dict, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Handles training of multiple ML models"""
    
    def __init__(self, disease_type: str, models_dir: str = "models"):
        """
        Initialize model trainer
        
        Args:
            disease_type: 'heart' or 'diabetes'
            models_dir: Directory to save models
        """
        self.disease_type = disease_type
        self.models_dir = Path(models_dir) / disease_type
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.best_params = {}
        
    def get_base_models(self) -> Dict[str, Any]:
        """
        Get base models with default parameters
        
        Returns:
            Dictionary of model name to model instance
        """
        models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000, random_state=42, n_jobs=-1
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=-1
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100, random_state=42, n_jobs=-1, eval_metric='logloss'
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=100, random_state=42, n_jobs=-1, verbose=-1
            ),
            'SVM': SVC(
                kernel='rbf', probability=True, random_state=42
            ),
            'Neural Network': MLPClassifier(
                hidden_layers=(100, 50), max_iter=500, random_state=42
            )
        }
        return models
    
    def optimize_logistic_regression(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Optimize Logistic Regression hyperparameters"""
        
        def objective(trial):
            params = {
                'C': trial.suggest_float('C', 0.001, 10.0, log=True),
                'penalty': trial.suggest_categorical('penalty', ['l1', 'l2']),
                'solver': trial.suggest_categorical('solver', ['liblinear', 'saga']),
                'max_iter': 1000,
                'random_state': 42,
                'n_jobs': -1
            }
            
            model = LogisticRegression(**params)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
            return scores.mean()
        
        study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=30, show_progress_bar=False)
        
        logger.info(f"Logistic Regression - Best AUC: {study.best_value:.4f}")
        return study.best_params
    
    def optimize_random_forest(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Optimize Random Forest hyperparameters"""
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 5, 30),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
                'random_state': 42,
                'n_jobs': -1
            }
            
            model = RandomForestClassifier(**params)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
            return scores.mean()
        
        study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=30, show_progress_bar=False)
        
        logger.info(f"Random Forest - Best AUC: {study.best_value:.4f}")
        return study.best_params
    
    def optimize_xgboost(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Optimize XGBoost hyperparameters"""
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 15),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'gamma': trial.suggest_float('gamma', 0, 5),
                'random_state': 42,
                'n_jobs': -1,
                'eval_metric': 'logloss'
            }
            
            model = xgb.XGBClassifier(**params)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
            return scores.mean()
        
        study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=30, show_progress_bar=False)
        
        logger.info(f"XGBoost - Best AUC: {study.best_value:.4f}")
        return study.best_params
    
    def optimize_lightgbm(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Optimize LightGBM hyperparameters"""
        
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 15),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
                'random_state': 42,
                'n_jobs': -1,
                'verbose': -1
            }
            
            model = lgb.LGBMClassifier(**params)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
            return scores.mean()
        
        study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=30, show_progress_bar=False)
        
        logger.info(f"LightGBM - Best AUC: {study.best_value:.4f}")
        return study.best_params
    
    def optimize_svm(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Optimize SVM hyperparameters"""
        
        def objective(trial):
            params = {
                'C': trial.suggest_float('C', 0.1, 10.0, log=True),
                'kernel': trial.suggest_categorical('kernel', ['rbf', 'poly']),
                'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
                'probability': True,
                'random_state': 42
            }
            
            if params['kernel'] == 'poly':
                params['degree'] = trial.suggest_int('degree', 2, 5)
            
            model = SVC(**params)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
            return scores.mean()
        
        study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=20, show_progress_bar=False)
        
        logger.info(f"SVM - Best AUC: {study.best_value:.4f}")
        return study.best_params
    
    def optimize_neural_network(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Optimize Neural Network hyperparameters"""
        
        def objective(trial):
            n_layers = trial.suggest_int('n_layers', 1, 3)
            hidden_layers = tuple([
                trial.suggest_int(f'n_units_l{i}', 50, 200)
                for i in range(n_layers)
            ])
            
            params = {
                'hidden_layer_sizes': hidden_layers,
                'activation': trial.suggest_categorical('activation', ['relu', 'tanh']),
                'alpha': trial.suggest_float('alpha', 0.0001, 0.01, log=True),
                'learning_rate': trial.suggest_categorical('learning_rate', ['constant', 'adaptive']),
                'max_iter': 500,
                'random_state': 42
            }
            
            model = MLPClassifier(**params)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
            return scores.mean()
        
        study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=20, show_progress_bar=False)
        
        logger.info(f"Neural Network - Best AUC: {study.best_value:.4f}")
        return study.best_params
    
    def train_optimized_models(self, X_train: np.ndarray, y_train: np.ndarray,
                              optimize: bool = True) -> Dict[str, Any]:
        """
        Train all models with optional hyperparameter optimization
        
        Args:
            X_train: Training features
            y_train: Training labels
            optimize: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary of trained models
        """
        logger.info(f"Training models for {self.disease_type} (optimize={optimize})")
        
        if optimize:
            logger.info("Optimizing Logistic Regression...")
            lr_params = self.optimize_logistic_regression(X_train, y_train)
            self.models['Logistic Regression'] = LogisticRegression(**lr_params, max_iter=1000, random_state=42, n_jobs=-1)
            
            logger.info("Optimizing Random Forest...")
            rf_params = self.optimize_random_forest(X_train, y_train)
            self.models['Random Forest'] = RandomForestClassifier(**rf_params, random_state=42, n_jobs=-1)
            
            logger.info("Optimizing XGBoost...")
            xgb_params = self.optimize_xgboost(X_train, y_train)
            self.models['XGBoost'] = xgb.XGBClassifier(**xgb_params, random_state=42, n_jobs=-1, eval_metric='logloss')
            
            logger.info("Optimizing LightGBM...")
            lgb_params = self.optimize_lightgbm(X_train, y_train)
            self.models['LightGBM'] = lgb.LGBMClassifier(**lgb_params, random_state=42, n_jobs=-1, verbose=-1)
            
            logger.info("Optimizing SVM...")
            svm_params = self.optimize_svm(X_train, y_train)
            self.models['SVM'] = SVC(**svm_params, probability=True, random_state=42)
            
            logger.info("Optimizing Neural Network...")
            nn_params = self.optimize_neural_network(X_train, y_train)
            self.models['Neural Network'] = MLPClassifier(**nn_params, max_iter=500, random_state=42)
        else:
            self.models = self.get_base_models()
        
        # Train all models
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            model.fit(X_train, y_train)
            
            # Save model
            model_path = self.models_dir / f"{name.replace(' ', '_').lower()}.pkl"
            joblib.dump(model, model_path)
            logger.info(f"{name} saved to {model_path}")
        
        logger.info("All models trained successfully")
        return self.models
    
    def create_stacking_ensemble(self, X_train: np.ndarray, y_train: np.ndarray) -> StackingClassifier:
        """
        Create a stacking ensemble of top models
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained stacking classifier
        """
        logger.info("Creating stacking ensemble...")
        
        # Base estimators
        estimators = [
            ('rf', self.models.get('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42))),
            ('xgb', self.models.get('XGBoost', xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'))),
            ('lgb', self.models.get('LightGBM', lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)))
        ]
        
        # Meta-learner
        final_estimator = LogisticRegression(random_state=42)
        
        # Create and train stacking classifier
        stacking_clf = StackingClassifier(
            estimators=estimators,
            final_estimator=final_estimator,
            cv=5,
            n_jobs=-1
        )
        
        stacking_clf.fit(X_train, y_train)
        
        # Save ensemble
        ensemble_path = self.models_dir / "stacking_ensemble.pkl"
        joblib.dump(stacking_clf, ensemble_path)
        logger.info(f"Stacking ensemble saved to {ensemble_path}")
        
        self.models['Stacking Ensemble'] = stacking_clf
        return stacking_clf
    
    def create_voting_ensemble(self, X_train: np.ndarray, y_train: np.ndarray) -> VotingClassifier:
        """
        Create a voting ensemble of top models
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained voting classifier
        """
        logger.info("Creating voting ensemble...")
        
        estimators = [
            ('rf', self.models.get('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42))),
            ('xgb', self.models.get('XGBoost', xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'))),
            ('lgb', self.models.get('LightGBM', lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)))
        ]
        
        voting_clf = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=-1
        )
        
        voting_clf.fit(X_train, y_train)
        
        # Save ensemble
        ensemble_path = self.models_dir / "voting_ensemble.pkl"
        joblib.dump(voting_clf, ensemble_path)
        logger.info(f"Voting ensemble saved to {ensemble_path}")
        
        self.models['Voting Ensemble'] = voting_clf
        return voting_clf
    
    def load_models(self) -> Dict[str, Any]:
        """Load all saved models"""
        loaded_models = {}
        
        for model_file in self.models_dir.glob("*.pkl"):
            model_name = model_file.stem.replace('_', ' ').title()
            loaded_models[model_name] = joblib.load(model_file)
            logger.info(f"Loaded {model_name}")
        
        self.models = loaded_models
        return loaded_models


if __name__ == "__main__":
    # Test model training
    from data_loader import DataLoader
    from preprocessing import DataPreprocessor
    
    loader = DataLoader()
    
    # Test heart disease
    print("\n=== Training Heart Disease Models ===")
    heart_df = loader.load_heart_data()
    heart_preprocessor = DataPreprocessor('heart')
    heart_data = heart_preprocessor.prepare_data(heart_df)
    
    heart_trainer = ModelTrainer('heart')
    heart_models = heart_trainer.train_optimized_models(
        heart_data['X_train'], 
        heart_data['y_train'],
        optimize=False  # Set to True for full optimization
    )
    
    print(f"\nTrained {len(heart_models)} models for heart disease")
