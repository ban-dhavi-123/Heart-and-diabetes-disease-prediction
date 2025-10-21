"""
Model Explainability Module
Provides SHAP and LIME explanations for model predictions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from lime import lime_tabular
import logging
from pathlib import Path
from typing import Any, Dict, List
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelExplainer:
    """Handles model explainability using SHAP and LIME"""
    
    def __init__(self, disease_type: str, output_dir: str = "explanations"):
        """
        Initialize explainer
        
        Args:
            disease_type: 'heart' or 'diabetes'
            output_dir: Directory to save explanations
        """
        self.disease_type = disease_type
        self.output_dir = Path(output_dir) / disease_type
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shap_explainer = None
        self.lime_explainer = None
        
    def create_shap_explainer(self, model: Any, X_train: np.ndarray,
                             feature_names: List[str]) -> None:
        """
        Create SHAP explainer
        
        Args:
            model: Trained model
            X_train: Training data for background
            feature_names: List of feature names
        """
        try:
            # Use TreeExplainer for tree-based models
            if hasattr(model, 'tree_'):
                self.shap_explainer = shap.TreeExplainer(model)
                logger.info("Created SHAP TreeExplainer")
            else:
                # Use KernelExplainer for other models (slower)
                background = shap.sample(X_train, min(100, len(X_train)))
                self.shap_explainer = shap.KernelExplainer(model.predict_proba, background)
                logger.info("Created SHAP KernelExplainer")
        except Exception as e:
            logger.warning(f"Could not create TreeExplainer: {e}. Using KernelExplainer...")
            background = shap.sample(X_train, min(100, len(X_train)))
            
            # Create prediction function
            def predict_fn(X):
                if hasattr(model, 'predict_proba'):
                    return model.predict_proba(X)[:, 1]
                else:
                    return model.predict(X)
            
            self.shap_explainer = shap.KernelExplainer(predict_fn, background)
            logger.info("Created SHAP KernelExplainer")
    
    def get_shap_values(self, X: np.ndarray) -> np.ndarray:
        """
        Get SHAP values for samples
        
        Args:
            X: Input samples
            
        Returns:
            SHAP values
        """
        if self.shap_explainer is None:
            raise ValueError("SHAP explainer not created. Call create_shap_explainer first.")
        
        shap_values = self.shap_explainer.shap_values(X)
        
        # Handle different SHAP value formats
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Get values for positive class
        
        return shap_values
    
    def plot_shap_summary(self, X: np.ndarray, feature_names: List[str],
                         max_display: int = 20, save: bool = True) -> plt.Figure:
        """
        Plot SHAP summary plot
        
        Args:
            X: Input samples
            feature_names: List of feature names
            max_display: Maximum number of features to display
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        shap_values = self.get_shap_values(X)
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X, feature_names=feature_names,
                         max_display=max_display, show=False)
        
        if save:
            save_path = self.output_dir / "shap_summary.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"SHAP summary plot saved to {save_path}")
        
        fig = plt.gcf()
        plt.close()
        return fig
    
    def plot_shap_waterfall(self, X: np.ndarray, feature_names: List[str],
                           sample_idx: int = 0, save: bool = True) -> plt.Figure:
        """
        Plot SHAP waterfall plot for a single prediction
        
        Args:
            X: Input samples
            feature_names: List of feature names
            sample_idx: Index of sample to explain
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        shap_values = self.get_shap_values(X)
        
        # Create explanation object
        if hasattr(self.shap_explainer, 'expected_value'):
            expected_value = self.shap_explainer.expected_value
            if isinstance(expected_value, list):
                expected_value = expected_value[1]
        else:
            expected_value = 0
        
        plt.figure(figsize=(10, 6))
        
        # Create a simple waterfall-like bar plot
        sample_shap = shap_values[sample_idx]
        sample_features = X[sample_idx]
        
        # Sort by absolute SHAP value
        indices = np.argsort(np.abs(sample_shap))[::-1][:15]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = ['red' if val > 0 else 'blue' for val in sample_shap[indices]]
        
        y_pos = np.arange(len(indices))
        ax.barh(y_pos, sample_shap[indices], color=colors, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{feature_names[i]} = {sample_features[i]:.2f}" 
                           for i in indices])
        ax.set_xlabel('SHAP Value (impact on prediction)')
        ax.set_title(f'Feature Impact on Prediction - Sample {sample_idx}')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax.grid(True, alpha=0.3, axis='x')
        
        if save:
            save_path = self.output_dir / f"shap_waterfall_sample_{sample_idx}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"SHAP waterfall plot saved to {save_path}")
        
        plt.close()
        return fig
    
    def plot_shap_force(self, X: np.ndarray, feature_names: List[str],
                       sample_idx: int = 0, save: bool = True) -> None:
        """
        Plot SHAP force plot for a single prediction
        
        Args:
            X: Input samples
            feature_names: List of feature names
            sample_idx: Index of sample to explain
            save: Whether to save the plot
        """
        shap_values = self.get_shap_values(X)
        
        if hasattr(self.shap_explainer, 'expected_value'):
            expected_value = self.shap_explainer.expected_value
            if isinstance(expected_value, list):
                expected_value = expected_value[1]
        else:
            expected_value = 0
        
        # Create force plot
        force_plot = shap.force_plot(
            expected_value,
            shap_values[sample_idx],
            X[sample_idx],
            feature_names=feature_names,
            show=False
        )
        
        if save:
            save_path = self.output_dir / f"shap_force_sample_{sample_idx}.html"
            shap.save_html(str(save_path), force_plot)
            logger.info(f"SHAP force plot saved to {save_path}")
    
    def get_feature_importance_shap(self, X: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
        """
        Get feature importance based on SHAP values
        
        Args:
            X: Input samples
            feature_names: List of feature names
            
        Returns:
            DataFrame with feature importance
        """
        shap_values = self.get_shap_values(X)
        
        # Calculate mean absolute SHAP value for each feature
        importance = np.abs(shap_values).mean(axis=0)
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def create_lime_explainer(self, X_train: np.ndarray, feature_names: List[str],
                             class_names: List[str] = None) -> None:
        """
        Create LIME explainer
        
        Args:
            X_train: Training data
            feature_names: List of feature names
            class_names: List of class names
        """
        if class_names is None:
            class_names = ['No Disease', 'Disease']
        
        self.lime_explainer = lime_tabular.LimeTabularExplainer(
            X_train,
            feature_names=feature_names,
            class_names=class_names,
            mode='classification',
            random_state=42
        )
        
        logger.info("Created LIME explainer")
    
    def explain_lime(self, model: Any, X: np.ndarray, sample_idx: int = 0,
                    num_features: int = 10, save: bool = True) -> Any:
        """
        Generate LIME explanation for a single prediction
        
        Args:
            model: Trained model
            X: Input samples
            sample_idx: Index of sample to explain
            num_features: Number of features to show
            save: Whether to save the explanation
            
        Returns:
            LIME explanation object
        """
        if self.lime_explainer is None:
            raise ValueError("LIME explainer not created. Call create_lime_explainer first.")
        
        # Get prediction function
        if hasattr(model, 'predict_proba'):
            predict_fn = model.predict_proba
        else:
            predict_fn = lambda x: np.column_stack([1 - model.predict(x), model.predict(x)])
        
        # Generate explanation
        explanation = self.lime_explainer.explain_instance(
            X[sample_idx],
            predict_fn,
            num_features=num_features
        )
        
        if save:
            # Save as HTML
            save_path = self.output_dir / f"lime_explanation_sample_{sample_idx}.html"
            explanation.save_to_file(str(save_path))
            logger.info(f"LIME explanation saved to {save_path}")
            
            # Save as image
            fig = explanation.as_pyplot_figure()
            save_path_img = self.output_dir / f"lime_explanation_sample_{sample_idx}.png"
            plt.savefig(save_path_img, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"LIME explanation image saved to {save_path_img}")
        
        return explanation
    
    def generate_text_explanation(self, model: Any, X: np.ndarray, 
                                 feature_names: List[str], sample_idx: int = 0) -> str:
        """
        Generate human-readable text explanation
        
        Args:
            model: Trained model
            X: Input samples
            feature_names: List of feature names
            sample_idx: Index of sample to explain
            
        Returns:
            Text explanation
        """
        # Get prediction
        prediction = model.predict(X[sample_idx:sample_idx+1])[0]
        
        if hasattr(model, 'predict_proba'):
            probability = model.predict_proba(X[sample_idx:sample_idx+1])[0]
            confidence = probability[1] if prediction == 1 else probability[0]
        else:
            confidence = 1.0
        
        # Get SHAP values
        shap_values = self.get_shap_values(X[sample_idx:sample_idx+1])[0]
        
        # Get top contributing features
        top_indices = np.argsort(np.abs(shap_values))[::-1][:5]
        
        # Build explanation
        risk_level = "HIGH" if prediction == 1 else "LOW"
        
        explanation = f"PREDICTION: {risk_level} Risk of {self.disease_type.title()} Disease\n"
        explanation += f"CONFIDENCE: {confidence * 100:.1f}%\n\n"
        explanation += "KEY FACTORS:\n"
        
        for i, idx in enumerate(top_indices, 1):
            feature = feature_names[idx]
            value = X[sample_idx, idx]
            impact = shap_values[idx]
            direction = "increases" if impact > 0 else "decreases"
            
            explanation += f"{i}. {feature} = {value:.2f} ({direction} risk by {abs(impact):.3f})\n"
        
        return explanation
    
    def explain_prediction(self, model: Any, X_train: np.ndarray, X_test: np.ndarray,
                          feature_names: List[str], sample_idx: int = 0) -> Dict[str, Any]:
        """
        Complete explanation pipeline for a single prediction
        
        Args:
            model: Trained model
            X_train: Training data
            X_test: Test data
            feature_names: List of feature names
            sample_idx: Index of sample to explain
            
        Returns:
            Dictionary with all explanations
        """
        logger.info(f"Generating explanations for sample {sample_idx}")
        
        # Create explainers
        self.create_shap_explainer(model, X_train, feature_names)
        self.create_lime_explainer(X_train, feature_names)
        
        # Generate SHAP explanations
        self.plot_shap_waterfall(X_test, feature_names, sample_idx)
        
        # Generate LIME explanation
        lime_exp = self.explain_lime(model, X_test, sample_idx)
        
        # Generate text explanation
        text_exp = self.generate_text_explanation(model, X_test, feature_names, sample_idx)
        
        logger.info("Explanations generated successfully")
        
        return {
            'text_explanation': text_exp,
            'lime_explanation': lime_exp,
            'shap_values': self.get_shap_values(X_test[sample_idx:sample_idx+1])[0]
        }


if __name__ == "__main__":
    # Test explainability
    from data_loader import DataLoader
    from preprocessing import DataPreprocessor
    from train_models import ModelTrainer
    
    loader = DataLoader()
    
    # Test heart disease
    print("\n=== Testing Heart Disease Explainability ===")
    heart_df = loader.load_heart_data()
    heart_preprocessor = DataPreprocessor('heart')
    heart_data = heart_preprocessor.prepare_data(heart_df)
    
    heart_trainer = ModelTrainer('heart')
    heart_models = heart_trainer.train_optimized_models(
        heart_data['X_train'], 
        heart_data['y_train'],
        optimize=False
    )
    
    # Explain Random Forest predictions
    rf_model = heart_models['Random Forest']
    explainer = ModelExplainer('heart')
    
    explanations = explainer.explain_prediction(
        rf_model,
        heart_data['X_train'],
        heart_data['X_test'],
        heart_data['feature_names'],
        sample_idx=0
    )
    
    print("\nText Explanation:")
    print(explanations['text_explanation'])
