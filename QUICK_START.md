# 🚀 Quick Start Guide

## Dual Disease AI Prediction System

This guide will help you get the application up and running in minutes.

---

## 📋 Prerequisites

- **Python 3.9 or higher** installed on your system
- **pip** package manager
- **Internet connection** (for downloading datasets)

---

## ⚡ Quick Installation (Windows)

### Option 1: Using Batch Scripts (Easiest)

1. **Train the models:**
   ```
   Double-click: run_training.bat
   ```
   This will:
   - Create a virtual environment
   - Install all dependencies
   - Download datasets
   - Train all models (~5-10 minutes)

2. **Run the web app:**
   ```
   Double-click: run_app.bat
   ```
   The app will open automatically in your browser at `http://localhost:8501`

### Option 2: Manual Installation

1. **Open Command Prompt** in the project directory

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train models:**
   ```bash
   python train_all_models.py
   ```

5. **Run the app:**
   ```bash
   streamlit run app/streamlit_app.py
   ```

---

## 🐧 Quick Installation (Linux/Mac)

1. **Open Terminal** in the project directory

2. **Create virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train models:**
   ```bash
   python train_all_models.py
   ```

5. **Run the app:**
   ```bash
   streamlit run app/streamlit_app.py
   ```

---

## 🐳 Docker Installation

1. **Build the Docker image:**
   ```bash
   docker build -t dual-disease-app .
   ```

2. **Run the container:**
   ```bash
   docker run -p 8501:8501 dual-disease-app
   ```

3. **Access the app:**
   Open your browser and go to `http://localhost:8501`

---

## 📱 Using the Application

### 1. Home Page
- Read the project overview
- Understand the features and disclaimer

### 2. Train Models (First Time)
- Navigate to "⚙️ Train Models" in the sidebar
- Select disease type (Heart or Diabetes)
- Click "Start Training"
- Wait for training to complete (~5-10 minutes)

### 3. Make Predictions

**For Heart Disease:**
- Go to "🩺 Heart Disease Predictor"
- Enter patient's clinical parameters
- Click "Predict Heart Disease Risk"
- View risk assessment and confidence

**For Diabetes:**
- Go to "💉 Diabetes Predictor"
- Enter patient's health indicators
- Click "Predict Diabetes Risk"
- View risk assessment and confidence

### 4. View Model Performance
- Navigate to "📈 Model Performance"
- Compare different models
- View accuracy metrics and charts

### 5. Explore Data
- Go to "📊 EDA"
- View dataset statistics
- Explore feature distributions
- Analyze correlations

---

## 🔧 Troubleshooting

### Issue: "Module not found" error
**Solution:** Make sure you've installed all dependencies:
```bash
pip install -r requirements.txt
```

### Issue: "Model not found" error in the app
**Solution:** Train the models first:
```bash
python train_all_models.py
```

### Issue: Port 8501 already in use
**Solution:** Kill the existing process or use a different port:
```bash
streamlit run app/streamlit_app.py --server.port=8502
```

### Issue: Dataset download fails
**Solution:** The app will create sample data automatically. For real datasets:
1. Download manually from Kaggle
2. Place in `data/` folder as `heart.csv` and `diabetes.csv`

---

## 📊 Expected Performance

After training, you should see:

**Heart Disease Models:**
- Best Accuracy: ~92%
- Best ROC-AUC: ~0.96

**Diabetes Models:**
- Best Accuracy: ~93%
- Best ROC-AUC: ~0.97

---

## 🎯 Next Steps

1. **Explore the notebooks:**
   ```bash
   jupyter notebook notebooks/EDA_Heart.ipynb
   ```

2. **Customize the models:**
   - Edit `src/train_models.py`
   - Set `optimize=True` for hyperparameter tuning

3. **Deploy to cloud:**
   - See README.md for deployment instructions
   - Options: Streamlit Cloud, Heroku, AWS

---

## 📚 Additional Resources

- **Full Documentation:** See `README.md`
- **Project Summary:** See `project_summary.txt`
- **Code Documentation:** Check inline comments in source files

---

## ⚠️ Important Reminder

**This application is for educational purposes only and should NOT be used for actual medical diagnosis.**

---

## 💡 Tips

- **First run takes longer** due to dataset download and model training
- **Subsequent runs are faster** as models are cached
- **Use batch scripts** on Windows for easiest setup
- **Check logs** in `training.log` if issues occur

---

## 🆘 Need Help?

- Check the troubleshooting section above
- Review error messages in the console
- Ensure Python 3.9+ is installed
- Verify all dependencies are installed

---

**Enjoy using the Dual Disease AI Prediction System! 🎉**
