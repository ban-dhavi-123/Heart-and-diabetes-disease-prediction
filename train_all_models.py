"""
Main Training Script
Trains all models for both Heart Disease and Diabetes prediction
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from data_loader import DataLoader
from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from train_models import ModelTrainer
from evaluation import ModelEvaluator
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def train_disease_models(disease_type: str, optimize: bool = False):
    """
    Train all models for a specific disease
    
    Args:
        disease_type: 'heart' or 'diabetes'
        optimize: Whether to perform hyperparameter optimization
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"TRAINING {disease_type.upper()} DISEASE MODELS")
    logger.info(f"{'='*80}\n")
    
    # Load data
    logger.info("Step 1: Loading data...")
    loader = DataLoader()
    if disease_type == 'heart':
        df = loader.load_heart_data()
        target_col = 'target'
    else:
        df = loader.load_diabetes_data()
        target_col = 'Outcome'
    
    logger.info(f"Loaded {len(df)} samples with {len(df.columns)} features")
    
    # Feature engineering
    logger.info("\nStep 2: Feature Engineering...")
    engineer = FeatureEngineer(disease_type)
    feature_result = engineer.engineer_and_select(
        df, target_col, method='importance', n_features=15
    )
    
    logger.info(f"Selected {len(feature_result['feature_names'])} features")
    logger.info(f"Top 5 features: {feature_result['feature_names'][:5]}")
    
    # Preprocessing
    logger.info("\nStep 3: Preprocessing data...")
    preprocessor = DataPreprocessor(disease_type)
    
    # Prepare data with engineered features
    df_engineered = feature_result['engineered_df']
    data = preprocessor.prepare_data(df_engineered, test_size=0.2, balance=True, scale=True)
    
    logger.info(f"Training samples: {data['X_train'].shape[0]}")
    logger.info(f"Test samples: {data['X_test'].shape[0]}")
    
    # Save scaler
    scaler_path = Path("models") / disease_type / "scaler.pkl"
    preprocessor.save_scaler(str(scaler_path))
    
    # Train models
    logger.info(f"\nStep 4: Training models (optimize={optimize})...")
    trainer = ModelTrainer(disease_type)
    models = trainer.train_optimized_models(
        data['X_train'],
        data['y_train'],
        optimize=optimize
    )
    
    logger.info(f"Trained {len(models)} models")
    
    # Create ensembles
    logger.info("\nStep 5: Creating ensemble models...")
    trainer.create_stacking_ensemble(data['X_train'], data['y_train'])
    trainer.create_voting_ensemble(data['X_train'], data['y_train'])
    
    # Evaluate models
    logger.info("\nStep 6: Evaluating models...")
    evaluator = ModelEvaluator(disease_type)
    comparison_df = evaluator.evaluate_all_models(
        trainer.models,
        data['X_test'],
        data['y_test'],
        generate_plots=True
    )
    
    logger.info("\nModel Performance Summary:")
    logger.info("\n" + comparison_df.to_string())
    
    # Best model
    best_model = comparison_df.loc[comparison_df['ROC-AUC'].idxmax()]
    logger.info(f"\n🏆 Best Model: {best_model['Model']}")
    logger.info(f"   Accuracy: {best_model['Accuracy']:.4f}")
    logger.info(f"   ROC-AUC: {best_model['ROC-AUC']:.4f}")
    
    logger.info(f"\n{'='*80}")
    logger.info(f"COMPLETED {disease_type.upper()} DISEASE MODEL TRAINING")
    logger.info(f"{'='*80}\n")
    
    return models, data, comparison_df


def main():
    """Main training pipeline"""
    
    logger.info("\n" + "="*80)
    logger.info("DUAL DISEASE AI PREDICTION SYSTEM - MODEL TRAINING")
    logger.info("="*80 + "\n")
    
    # Configuration
    OPTIMIZE = False  # Set to True for full hyperparameter optimization (takes longer)
    
    if OPTIMIZE:
        logger.warning("⚠️  Hyperparameter optimization is ENABLED. This will take 30-60 minutes.")
    else:
        logger.info("ℹ️  Using default hyperparameters. Training will take ~5-10 minutes.")
    
    try:
        # Train Heart Disease models
        heart_models, heart_data, heart_comparison = train_disease_models('heart', optimize=OPTIMIZE)
        
        # Train Diabetes models
        diabetes_models, diabetes_data, diabetes_comparison = train_disease_models('diabetes', optimize=OPTIMIZE)
        
        # Summary
        logger.info("\n" + "="*80)
        logger.info("TRAINING SUMMARY")
        logger.info("="*80 + "\n")
        
        logger.info("HEART DISEASE:")
        logger.info(f"  Best Model: {heart_comparison.loc[heart_comparison['ROC-AUC'].idxmax(), 'Model']}")
        logger.info(f"  Best ROC-AUC: {heart_comparison['ROC-AUC'].max():.4f}")
        logger.info(f"  Best Accuracy: {heart_comparison['Accuracy'].max():.4f}")
        
        logger.info("\nDIABETES:")
        logger.info(f"  Best Model: {diabetes_comparison.loc[diabetes_comparison['ROC-AUC'].idxmax(), 'Model']}")
        logger.info(f"  Best ROC-AUC: {diabetes_comparison['ROC-AUC'].max():.4f}")
        logger.info(f"  Best Accuracy: {diabetes_comparison['Accuracy'].max():.4f}")
        
        logger.info("\n" + "="*80)
        logger.info("✅ ALL MODELS TRAINED SUCCESSFULLY!")
        logger.info("="*80 + "\n")
        
        logger.info("Next steps:")
        logger.info("1. Run the Streamlit app: streamlit run app/streamlit_app.py")
        logger.info("2. Check results in the 'results/' directory")
        logger.info("3. View model files in the 'models/' directory")
        
    except Exception as e:
        logger.error(f"\n❌ Error during training: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
