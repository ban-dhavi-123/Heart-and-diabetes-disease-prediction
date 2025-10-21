"""
Model Evaluation Module
Evaluates models using multiple metrics and generates visualizations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, auc
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import logging
from pathlib import Path
from typing import Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)


class ModelEvaluator:
    """Handles model evaluation and visualization"""
    
    def __init__(self, disease_type: str, output_dir: str = "results"):
        """
        Initialize evaluator
        
        Args:
            disease_type: 'heart' or 'diabetes'
            output_dir: Directory to save results
        """
        self.disease_type = disease_type
        self.output_dir = Path(output_dir) / disease_type
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}
        
    def evaluate_model(self, model: Any, X_test: np.ndarray, y_test: np.ndarray,
                      model_name: str) -> Dict[str, float]:
        """
        Evaluate a single model
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.0
        }
        
        logger.info(f"{model_name} - Accuracy: {metrics['accuracy']:.4f}, ROC-AUC: {metrics['roc_auc']:.4f}")
        
        self.results[model_name] = {
            'metrics': metrics,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        return metrics
    
    def cross_validate_model(self, model: Any, X: np.ndarray, y: np.ndarray,
                            cv: int = 5) -> Dict[str, np.ndarray]:
        """
        Perform cross-validation
        
        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            cv: Number of folds
            
        Returns:
            Dictionary of cross-validation scores
        """
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        scores = {
            'accuracy': cross_val_score(model, X, y, cv=cv_splitter, scoring='accuracy', n_jobs=-1),
            'precision': cross_val_score(model, X, y, cv=cv_splitter, scoring='precision', n_jobs=-1),
            'recall': cross_val_score(model, X, y, cv=cv_splitter, scoring='recall', n_jobs=-1),
            'f1': cross_val_score(model, X, y, cv=cv_splitter, scoring='f1', n_jobs=-1),
            'roc_auc': cross_val_score(model, X, y, cv=cv_splitter, scoring='roc_auc', n_jobs=-1)
        }
        
        return scores
    
    def plot_confusion_matrix(self, y_test: np.ndarray, y_pred: np.ndarray,
                             model_name: str, save: bool = True) -> plt.Figure:
        """
        Plot confusion matrix
        
        Args:
            y_test: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        cm = confusion_matrix(y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['No Disease', 'Disease'],
                   yticklabels=['No Disease', 'Disease'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(f'Confusion Matrix - {model_name}')
        
        if save:
            save_path = self.output_dir / f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.close()
        return fig
    
    def plot_roc_curve(self, y_test: np.ndarray, y_pred_proba: np.ndarray,
                      model_name: str, save: bool = True) -> plt.Figure:
        """
        Plot ROC curve
        
        Args:
            y_test: True labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve - {model_name}')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        if save:
            save_path = self.output_dir / f"roc_curve_{model_name.replace(' ', '_').lower()}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        
        plt.close()
        return fig
    
    def plot_precision_recall_curve(self, y_test: np.ndarray, y_pred_proba: np.ndarray,
                                    model_name: str, save: bool = True) -> plt.Figure:
        """
        Plot Precision-Recall curve
        
        Args:
            y_test: True labels
            y_pred_proba: Predicted probabilities
            model_name: Name of the model
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = auc(recall, precision)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.2f})')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'Precision-Recall Curve - {model_name}')
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        
        if save:
            save_path = self.output_dir / f"pr_curve_{model_name.replace(' ', '_').lower()}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"PR curve saved to {save_path}")
        
        plt.close()
        return fig
    
    def compare_models(self, save: bool = True) -> pd.DataFrame:
        """
        Compare all evaluated models
        
        Args:
            save: Whether to save the comparison
            
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for model_name, result in self.results.items():
            metrics = result['metrics']
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'ROC-AUC': metrics['roc_auc']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('ROC-AUC', ascending=False)
        
        if save:
            save_path = self.output_dir / "model_comparison.csv"
            comparison_df.to_csv(save_path, index=False)
            logger.info(f"Model comparison saved to {save_path}")
        
        return comparison_df
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame = None,
                             save: bool = True) -> plt.Figure:
        """
        Plot model comparison
        
        Args:
            comparison_df: DataFrame with model comparison
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        if comparison_df is None:
            comparison_df = self.compare_models(save=False)
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(comparison_df))
        width = 0.15
        
        for i, metric in enumerate(metrics):
            offset = width * (i - 2)
            ax.bar(x + offset, comparison_df[metric], width, label=metric)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title(f'Model Performance Comparison - {self.disease_type.title()}')
        ax.set_xticks(x)
        ax.set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        
        if save:
            save_path = self.output_dir / "model_comparison.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison plot saved to {save_path}")
        
        plt.close()
        return fig
    
    def generate_classification_report(self, y_test: np.ndarray, y_pred: np.ndarray,
                                      model_name: str, save: bool = True) -> str:
        """
        Generate classification report
        
        Args:
            y_test: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            save: Whether to save the report
            
        Returns:
            Classification report as string
        """
        report = classification_report(y_test, y_pred, 
                                      target_names=['No Disease', 'Disease'])
        
        if save:
            save_path = self.output_dir / f"classification_report_{model_name.replace(' ', '_').lower()}.txt"
            with open(save_path, 'w') as f:
                f.write(f"Classification Report - {model_name}\n")
                f.write("=" * 50 + "\n\n")
                f.write(report)
            logger.info(f"Classification report saved to {save_path}")
        
        return report
    
    def evaluate_all_models(self, models: Dict[str, Any], X_test: np.ndarray,
                           y_test: np.ndarray, generate_plots: bool = True) -> pd.DataFrame:
        """
        Evaluate all models and generate reports
        
        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test labels
            generate_plots: Whether to generate plots
            
        Returns:
            DataFrame with model comparison
        """
        logger.info(f"Evaluating {len(models)} models for {self.disease_type}")
        
        for model_name, model in models.items():
            # Evaluate model
            self.evaluate_model(model, X_test, y_test, model_name)
            
            if generate_plots:
                # Generate plots
                y_pred = self.results[model_name]['y_pred']
                y_pred_proba = self.results[model_name]['y_pred_proba']
                
                self.plot_confusion_matrix(y_test, y_pred, model_name)
                self.plot_roc_curve(y_test, y_pred_proba, model_name)
                self.plot_precision_recall_curve(y_test, y_pred_proba, model_name)
                self.generate_classification_report(y_test, y_pred, model_name)
        
        # Compare models
        comparison_df = self.compare_models()
        self.plot_model_comparison(comparison_df)
        
        logger.info("Evaluation completed")
        return comparison_df


if __name__ == "__main__":
    # Test evaluation
    from data_loader import DataLoader
    from preprocessing import DataPreprocessor
    from train_models import ModelTrainer
    
    loader = DataLoader()
    
    # Test heart disease
    print("\n=== Evaluating Heart Disease Models ===")
    heart_df = loader.load_heart_data()
    heart_preprocessor = DataPreprocessor('heart')
    heart_data = heart_preprocessor.prepare_data(heart_df)
    
    heart_trainer = ModelTrainer('heart')
    heart_models = heart_trainer.train_optimized_models(
        heart_data['X_train'], 
        heart_data['y_train'],
        optimize=False
    )
    
    heart_evaluator = ModelEvaluator('heart')
    heart_comparison = heart_evaluator.evaluate_all_models(
        heart_models,
        heart_data['X_test'],
        heart_data['y_test']
    )
    
    print("\nModel Comparison:")
    print(heart_comparison)
