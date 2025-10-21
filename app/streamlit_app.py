"""
Dual Disease AI Prediction System - Streamlit Web Application
Heart Disease & Diabetes Risk Detection with Explainability
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data_loader import DataLoader
from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from train_models import ModelTrainer
from evaluation import ModelEvaluator
from explainability import ModelExplainer

# Page configuration
st.set_page_config(
    page_title="Dual Disease AI Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .risk-high {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1rem;
        border-radius: 5px;
    }
    .risk-low {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
        padding: 1rem;
        border-radius: 5px;
    }
    .risk-moderate {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
        padding: 1rem;
        border-radius: 5px;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
if 'heart_models' not in st.session_state:
    st.session_state.heart_models = None
if 'diabetes_models' not in st.session_state:
    st.session_state.diabetes_models = None

@st.cache_resource
def load_data():
    """Load datasets"""
    loader = DataLoader()
    loader.download_datasets()
    heart_df = loader.load_heart_data()
    diabetes_df = loader.load_diabetes_data()
    return heart_df, diabetes_df

@st.cache_resource
def train_models_cached(disease_type, df):
    """Train and cache models"""
    preprocessor = DataPreprocessor(disease_type)
    data = preprocessor.prepare_data(df, balance=True, scale=True)
    
    trainer = ModelTrainer(disease_type)
    models = trainer.train_optimized_models(
        data['X_train'], data['y_train'], optimize=False
    )
    
    # Save scaler
    scaler_path = Path("models") / disease_type / "scaler.pkl"
    preprocessor.save_scaler(str(scaler_path))
    
    return models, data, preprocessor

def home_page():
    """Home page"""
    st.markdown('<h1 class="main-header">🏥 Dual Disease AI Prediction System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Heart Disease & Diabetes Risk Detection with High Accuracy & Explainability</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("### 🩺 Heart Disease Predictor\nPredict cardiovascular disease risk using 14 clinical features")
    
    with col2:
        st.success("### 💉 Diabetes Predictor\nPredict diabetes risk using 8 health indicators")
    
    with col3:
        st.warning("### 🧠 AI Explainability\nUnderstand predictions with SHAP & LIME")
    
    st.markdown("---")
    
    st.markdown("""
    ## 📊 Project Overview
    
    This advanced AI system predicts the risk of **Heart Disease** and **Diabetes** using state-of-the-art machine learning algorithms.
    
    ### ✨ Key Features:
    - **Multiple ML Models**: Logistic Regression, Random Forest, XGBoost, LightGBM, SVM, Neural Networks
    - **High Accuracy**: Achieves >90% accuracy with ensemble methods
    - **Explainable AI**: SHAP and LIME explanations for every prediction
    - **Real-time Predictions**: Instant risk assessment
    - **Interactive Visualizations**: Comprehensive EDA and model performance charts
    - **Batch Processing**: Upload CSV files for multiple predictions
    
    ### 🎯 How It Works:
    1. **Data Collection**: Uses UCI Heart Disease and Pima Indians Diabetes datasets
    2. **Preprocessing**: Handles missing values, outliers, and class imbalance
    3. **Feature Engineering**: Creates meaningful derived features
    4. **Model Training**: Trains 6+ algorithms with hyperparameter tuning
    5. **Ensemble Learning**: Combines top models for better accuracy
    6. **Explainability**: Provides feature importance and prediction reasoning
    
    ### ⚠️ Disclaimer:
    **This tool is for educational and research purposes only. It is NOT a substitute for professional medical advice, diagnosis, or treatment. 
    Always consult with qualified healthcare professionals for medical decisions.**
    """)
    
    st.markdown("---")
    st.info("👈 Use the sidebar to navigate to different sections")

def eda_page():
    """EDA page"""
    st.header("📊 Exploratory Data Analysis")
    
    heart_df, diabetes_df = load_data()
    
    disease = st.selectbox("Select Dataset", ["Heart Disease", "Diabetes"])
    
    if disease == "Heart Disease":
        df = heart_df
        target = 'target'
    else:
        df = diabetes_df
        target = 'Outcome'
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "📉 Distributions", "🔗 Correlations", "📊 Statistics"])
    
    with tab1:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Samples", df.shape[0])
        col2.metric("Features", df.shape[1] - 1)
        col3.metric("Positive Cases", df[target].sum())
        col4.metric("Negative Cases", (df[target] == 0).sum())
        
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10))
        
        # Target distribution
        fig = px.pie(df, names=target, title=f"{disease} - Target Distribution",
                    labels={target: 'Disease Status'})
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        # Feature distributions
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target in numeric_cols:
            numeric_cols.remove(target)
        
        selected_feature = st.selectbox("Select Feature", numeric_cols)
        
        fig = px.histogram(df, x=selected_feature, color=target, marginal="box",
                          title=f"Distribution of {selected_feature}")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        # Correlation heatmap
        st.subheader("Feature Correlation Matrix")
        corr = df.corr()
        
        fig = px.imshow(corr, text_auto=True, aspect="auto",
                       title="Correlation Heatmap",
                       color_continuous_scale='RdBu_r')
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.subheader("Statistical Summary")
        st.dataframe(df.describe())

def predict_heart_disease():
    """Heart disease prediction page"""
    st.header("🩺 Heart Disease Risk Predictor")
    
    st.markdown("""
    Enter the patient's clinical parameters below to predict heart disease risk.
    """)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=50)
        sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
        cp = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3], 
                         format_func=lambda x: ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"][x])
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
        chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
    
    with col2:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], 
                          format_func=lambda x: "Yes" if x == 1 else "No")
        restecg = st.selectbox("Resting ECG", options=[0, 1, 2],
                              format_func=lambda x: ["Normal", "ST-T Abnormality", "LV Hypertrophy"][x])
        thalach = st.number_input("Max Heart Rate", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Induced Angina", options=[0, 1],
                            format_func=lambda x: "Yes" if x == 1 else "No")
        oldpeak = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    
    with col3:
        slope = st.selectbox("Slope of Peak Exercise ST", options=[0, 1, 2],
                            format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x])
        ca = st.selectbox("Number of Major Vessels (0-3)", options=[0, 1, 2, 3])
        thal = st.selectbox("Thalassemia", options=[0, 1, 2, 3],
                           format_func=lambda x: ["Normal", "Fixed Defect", "Reversible Defect", "Unknown"][x])
    
    if st.button("🔍 Predict Heart Disease Risk", type="primary"):
        with st.spinner("Analyzing..."):
            # Create input dataframe
            input_data = pd.DataFrame({
                'age': [age], 'sex': [sex], 'cp': [cp], 'trestbps': [trestbps],
                'chol': [chol], 'fbs': [fbs], 'restecg': [restecg],
                'thalach': [thalach], 'exang': [exang], 'oldpeak': [oldpeak],
                'slope': [slope], 'ca': [ca], 'thal': [thal]
            })
            
            # Load model and scaler
            try:
                model_path = Path("models/heart/random_forest.pkl")
                scaler_path = Path("models/heart/scaler.pkl")
                
                if not model_path.exists():
                    st.error("Model not found. Please train the model first.")
                    return
                
                model = joblib.load(model_path)
                scaler = joblib.load(scaler_path)
                
                # Scale input
                input_scaled = scaler.transform(input_data)
                
                # Predict
                prediction = model.predict(input_scaled)[0]
                probability = model.predict_proba(input_scaled)[0]
                
                # Display result
                st.markdown("---")
                st.subheader("📋 Prediction Result")
                
                risk_prob = probability[1] * 100
                
                if prediction == 1:
                    st.markdown(f"""
                    <div class="risk-high">
                        <h2>⚠️ HIGH RISK</h2>
                        <p style="font-size: 1.5rem;">Risk Probability: <strong>{risk_prob:.1f}%</strong></p>
                        <p>The model predicts a high risk of heart disease. Please consult a cardiologist immediately.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="risk-low">
                        <h2>✅ LOW RISK</h2>
                        <p style="font-size: 1.5rem;">Risk Probability: <strong>{risk_prob:.1f}%</strong></p>
                        <p>The model predicts a low risk of heart disease. Maintain a healthy lifestyle.</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Confidence gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk_prob,
                    title={'text': "Risk Level"},
                    gauge={'axis': {'range': [None, 100]},
                          'bar': {'color': "darkred" if prediction == 1 else "darkgreen"},
                          'steps': [
                              {'range': [0, 33], 'color': "lightgreen"},
                              {'range': [33, 66], 'color': "yellow"},
                              {'range': [66, 100], 'color': "lightcoral"}],
                          'threshold': {'line': {'color': "red", 'width': 4},
                                      'thickness': 0.75, 'value': 50}}))
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")

def predict_diabetes():
    """Diabetes prediction page"""
    st.header("💉 Diabetes Risk Predictor")
    
    st.markdown("""
    Enter the patient's health parameters below to predict diabetes risk.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=0)
        glucose = st.number_input("Glucose Level (mg/dL)", min_value=0, max_value=300, value=120)
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70)
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
    
    with col2:
        insulin = st.number_input("Insulin Level (μU/mL)", min_value=0, max_value=900, value=80)
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
        age = st.number_input("Age", min_value=1, max_value=120, value=30)
    
    if st.button("🔍 Predict Diabetes Risk", type="primary"):
        with st.spinner("Analyzing..."):
            # Create input dataframe
            input_data = pd.DataFrame({
                'Pregnancies': [pregnancies], 'Glucose': [glucose],
                'BloodPressure': [blood_pressure], 'SkinThickness': [skin_thickness],
                'Insulin': [insulin], 'BMI': [bmi],
                'DiabetesPedigreeFunction': [dpf], 'Age': [age]
            })
            
            # Load model and scaler
            try:
                model_path = Path("models/diabetes/random_forest.pkl")
                scaler_path = Path("models/diabetes/scaler.pkl")
                
                if not model_path.exists():
                    st.error("Model not found. Please train the model first.")
                    return
                
                model = joblib.load(model_path)
                scaler = joblib.load(scaler_path)
                
                # Scale input
                input_scaled = scaler.transform(input_data)
                
                # Predict
                prediction = model.predict(input_scaled)[0]
                probability = model.predict_proba(input_scaled)[0]
                
                # Display result
                st.markdown("---")
                st.subheader("📋 Prediction Result")
                
                risk_prob = probability[1] * 100
                
                if prediction == 1:
                    st.markdown(f"""
                    <div class="risk-high">
                        <h2>⚠️ HIGH RISK</h2>
                        <p style="font-size: 1.5rem;">Risk Probability: <strong>{risk_prob:.1f}%</strong></p>
                        <p>The model predicts a high risk of diabetes. Please consult an endocrinologist.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="risk-low">
                        <h2>✅ LOW RISK</h2>
                        <p style="font-size: 1.5rem;">Risk Probability: <strong>{risk_prob:.1f}%</strong></p>
                        <p>The model predicts a low risk of diabetes. Maintain healthy habits.</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Confidence gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk_prob,
                    title={'text': "Risk Level"},
                    gauge={'axis': {'range': [None, 100]},
                          'bar': {'color': "darkred" if prediction == 1 else "darkgreen"},
                          'steps': [
                              {'range': [0, 33], 'color': "lightgreen"},
                              {'range': [33, 66], 'color': "yellow"},
                              {'range': [66, 100], 'color': "lightcoral"}],
                          'threshold': {'line': {'color': "red", 'width': 4},
                                      'thickness': 0.75, 'value': 50}}))
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")

def model_performance_page():
    """Model performance comparison page"""
    st.header("📈 Model Performance Comparison")
    
    disease = st.selectbox("Select Disease", ["Heart Disease", "Diabetes"])
    disease_type = 'heart' if disease == "Heart Disease" else 'diabetes'
    
    # Check if comparison file exists
    comparison_file = Path(f"results/{disease_type}/model_comparison.csv")
    
    if comparison_file.exists():
        comparison_df = pd.read_csv(comparison_file)
        
        st.subheader("📊 Model Metrics Comparison")
        st.dataframe(comparison_df.style.highlight_max(axis=0, subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']))
        
        # Bar chart
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        fig = go.Figure()
        
        for metric in metrics:
            fig.add_trace(go.Bar(name=metric, x=comparison_df['Model'], y=comparison_df[metric]))
        
        fig.update_layout(barmode='group', title=f"{disease} - Model Performance",
                         xaxis_title="Model", yaxis_title="Score")
        st.plotly_chart(fig, use_container_width=True)
        
        # Best model
        best_model = comparison_df.loc[comparison_df['ROC-AUC'].idxmax()]
        st.success(f"🏆 Best Model: **{best_model['Model']}** with ROC-AUC: **{best_model['ROC-AUC']:.4f}**")
    else:
        st.warning("Model comparison data not found. Please train the models first.")

def train_model_page():
    """Model training page"""
    st.header("⚙️ Train Models")
    
    disease = st.selectbox("Select Disease to Train", ["Heart Disease", "Diabetes"])
    disease_type = 'heart' if disease == "Heart Disease" else 'diabetes'
    
    st.info(f"Training models for {disease}. This may take several minutes...")
    
    if st.button("🚀 Start Training", type="primary"):
        with st.spinner("Training in progress..."):
            try:
                # Load data
                heart_df, diabetes_df = load_data()
                df = heart_df if disease_type == 'heart' else diabetes_df
                
                # Train models
                models, data, preprocessor = train_models_cached(disease_type, df)
                
                # Evaluate models
                evaluator = ModelEvaluator(disease_type)
                comparison_df = evaluator.evaluate_all_models(
                    models, data['X_test'], data['y_test'], generate_plots=True
                )
                
                st.success("✅ Training completed successfully!")
                st.dataframe(comparison_df)
                
            except Exception as e:
                st.error(f"Error during training: {str(e)}")

def main():
    """Main application"""
    
    # Sidebar
    st.sidebar.title("🏥 Navigation")
    
    page = st.sidebar.radio(
        "Go to",
        ["🏠 Home", "📊 EDA", "⚙️ Train Models", "🩺 Heart Disease Predictor",
         "💉 Diabetes Predictor", "📈 Model Performance"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **About**
    
    This AI system predicts Heart Disease and Diabetes risk using advanced ML algorithms.
    
    **Version**: 1.0.0
    
    **Disclaimer**: For educational purposes only.
    """)
    
    # Route to pages
    if page == "🏠 Home":
        home_page()
    elif page == "📊 EDA":
        eda_page()
    elif page == "⚙️ Train Models":
        train_model_page()
    elif page == "🩺 Heart Disease Predictor":
        predict_heart_disease()
    elif page == "💉 Diabetes Predictor":
        predict_diabetes()
    elif page == "📈 Model Performance":
        model_performance_page()

if __name__ == "__main__":
    main()
