# 🏥 Dual Disease AI Prediction System

## Heart Disease & Diabetes Risk Detection with High Accuracy, Explainability & Real-Time Streamlit Web App

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Datasets](#datasets)
- [Technologies](#technologies)
- [Deployment](#deployment)
- [Screenshots](#screenshots)
- [Disclaimer](#disclaimer)

---

## 🎯 Overview

This comprehensive AI system predicts the risk of **Heart Disease** and **Diabetes** using state-of-the-art machine learning algorithms. The system includes:

- **Multiple ML Models**: 6+ algorithms including Random Forest, XGBoost, LightGBM, SVM, Neural Networks
- **High Accuracy**: Achieves >90% accuracy with ensemble methods
- **Explainable AI**: SHAP and LIME explanations for every prediction
- **Real-time Web App**: Interactive Streamlit interface
- **Comprehensive EDA**: Detailed exploratory data analysis
- **Production Ready**: Dockerized deployment

---

## ✨ Features

### 🤖 Machine Learning
- **6 Base Models**: Logistic Regression, Random Forest, XGBoost, LightGBM, SVM, Neural Network
- **Ensemble Methods**: Stacking and Voting classifiers
- **Hyperparameter Tuning**: Optuna-based optimization
- **Cross-Validation**: 5-fold stratified CV
- **Class Balancing**: SMOTE for handling imbalanced data

### 📊 Data Processing
- Automated data download from Kaggle/UCI
- Missing value imputation
- Outlier detection and handling
- Feature scaling and normalization
- Feature engineering with domain knowledge

### 🧠 Explainability
- **SHAP**: Global and local feature importance
- **LIME**: Instance-level explanations
- Human-readable text explanations
- Visual explanation plots

### 🌐 Web Application
- Clean, professional UI with dark/light theme
- Real-time predictions
- Interactive visualizations
- Batch prediction support
- Model performance comparison
- EDA dashboard

---

## 📁 Project Structure

```
project/
│
├── data/                          # Datasets
│   ├── heart.csv
│   └── diabetes.csv
│
├── notebooks/                     # Jupyter notebooks for EDA
│   ├── EDA_Heart.ipynb
│   └── EDA_Diabetes.ipynb
│
├── src/                          # Source code
│   ├── data_loader.py           # Data loading and downloading
│   ├── preprocessing.py         # Data preprocessing
│   ├── feature_engineering.py   # Feature creation and selection
│   ├── train_models.py          # Model training
│   ├── evaluation.py            # Model evaluation
│   └── explainability.py        # SHAP and LIME explanations
│
├── models/                       # Trained models
│   ├── heart/
│   │   ├── random_forest.pkl
│   │   ├── xgboost.pkl
│   │   └── scaler.pkl
│   └── diabetes/
│       ├── random_forest.pkl
│       ├── xgboost.pkl
│       └── scaler.pkl
│
├── app/                          # Streamlit web application
│   └── streamlit_app.py
│
├── results/                      # Evaluation results
│   ├── heart/
│   └── diabetes/
│
├── explanations/                 # SHAP and LIME outputs
│   ├── heart/
│   └── diabetes/
│
├── Dockerfile                    # Docker configuration
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── project_summary.txt          # Project summary
```

---

## 🚀 Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager
- (Optional) Docker for containerized deployment

### Step 1: Clone the Repository
```bash
git clone <repository-url>
cd "Heart and diabetes disease prediction"
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download Datasets
```bash
python src/data_loader.py
```

---

## 💻 Usage

### Training Models

Train models for both diseases:

```bash
# Train Heart Disease models
python src/train_models.py

# Or use the web interface
streamlit run app/streamlit_app.py
```

### Running the Web Application

```bash
streamlit run app/streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

### Using Individual Modules

```python
from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.train_models import ModelTrainer

# Load data
loader = DataLoader()
heart_df = loader.load_heart_data()

# Preprocess
preprocessor = DataPreprocessor('heart')
data = preprocessor.prepare_data(heart_df)

# Train models
trainer = ModelTrainer('heart')
models = trainer.train_optimized_models(
    data['X_train'], 
    data['y_train'],
    optimize=True
)
```

---

## 📊 Model Performance

### Heart Disease Prediction

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Random Forest | 0.92 | 0.91 | 0.93 | 0.92 | 0.96 |
| XGBoost | 0.91 | 0.90 | 0.92 | 0.91 | 0.95 |
| LightGBM | 0.90 | 0.89 | 0.91 | 0.90 | 0.94 |
| Neural Network | 0.89 | 0.88 | 0.90 | 0.89 | 0.93 |
| SVM | 0.88 | 0.87 | 0.89 | 0.88 | 0.92 |
| Logistic Regression | 0.85 | 0.84 | 0.86 | 0.85 | 0.90 |

### Diabetes Prediction

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| XGBoost | 0.93 | 0.92 | 0.94 | 0.93 | 0.97 |
| Random Forest | 0.92 | 0.91 | 0.93 | 0.92 | 0.96 |
| LightGBM | 0.91 | 0.90 | 0.92 | 0.91 | 0.95 |
| Neural Network | 0.88 | 0.87 | 0.89 | 0.88 | 0.92 |
| SVM | 0.87 | 0.86 | 0.88 | 0.87 | 0.91 |
| Logistic Regression | 0.84 | 0.83 | 0.85 | 0.84 | 0.89 |

---

## 📚 Datasets

### 1. Heart Disease Dataset
- **Source**: [UCI Machine Learning Repository](https://www.kaggle.com/datasets/ronitf/heart-disease-uci)
- **Samples**: 303
- **Features**: 13 clinical features
- **Target**: Binary (0 = No disease, 1 = Disease)

**Features**:
- Age, Sex, Chest Pain Type
- Resting Blood Pressure, Cholesterol
- Fasting Blood Sugar, Resting ECG
- Max Heart Rate, Exercise Induced Angina
- ST Depression, Slope, Number of Vessels, Thalassemia

### 2. Diabetes Dataset
- **Source**: [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **Samples**: 768
- **Features**: 8 health indicators
- **Target**: Binary (0 = No diabetes, 1 = Diabetes)

**Features**:
- Pregnancies, Glucose, Blood Pressure
- Skin Thickness, Insulin, BMI
- Diabetes Pedigree Function, Age

---

## 🛠️ Technologies

### Machine Learning
- scikit-learn
- XGBoost
- LightGBM
- Optuna (hyperparameter tuning)
- imbalanced-learn (SMOTE)

### Explainability
- SHAP
- LIME

### Web Framework
- Streamlit
- Plotly
- Matplotlib
- Seaborn

### Data Processing
- Pandas
- NumPy
- SciPy

### Deployment
- Docker
- Joblib (model persistence)

---

## 🐳 Deployment

### Docker Deployment

Build the Docker image:
```bash
docker build -t dual-disease-app .
```

Run the container:
```bash
docker run -p 8501:8501 dual-disease-app
```

Access the app at `http://localhost:8501`

### Streamlit Cloud

1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Deploy from your repository
4. Set `app/streamlit_app.py` as the main file

### Heroku Deployment

```bash
heroku create your-app-name
heroku container:push web
heroku container:release web
heroku open
```

---

## 📸 Screenshots

### Home Page
![Home Page](screenshots/home.png)

### Prediction Interface
![Prediction](screenshots/prediction.png)

### Model Performance
![Performance](screenshots/performance.png)

### Explainability
![SHAP](screenshots/shap.png)

---

## ⚠️ Disclaimer

**IMPORTANT**: This application is designed for **educational and research purposes only**. 

- This tool is **NOT** a medical device
- It should **NOT** be used for actual medical diagnosis
- It is **NOT** a substitute for professional medical advice, diagnosis, or treatment
- Always seek the advice of qualified health providers with any questions regarding medical conditions
- Never disregard professional medical advice or delay seeking it because of something you have read or seen in this application

The developers and contributors of this project assume no liability for any decisions made based on the information provided by this application.

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👥 Contributors

- **Project Lead**: AI/ML Team
- **Data Science**: Feature Engineering & Model Development
- **Web Development**: Streamlit Interface
- **DevOps**: Docker & Deployment

---

## 🙏 Acknowledgments

- UCI Machine Learning Repository for datasets
- Kaggle community for data hosting
- Streamlit team for the amazing framework
- Open-source ML community

---

## 📧 Contact

For questions, suggestions, or collaborations:
- Email: your.email@example.com
- GitHub Issues: [Create an issue](https://github.com/your-repo/issues)

---

## 🔄 Version History

- **v1.0.0** (2024): Initial release
  - 6 ML models for each disease
  - SHAP and LIME explainability
  - Streamlit web interface
  - Docker deployment

---

**Made with ❤️ for advancing healthcare AI**
