"""
Installation Test Script
Verifies that all dependencies are installed correctly
"""

import sys
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported"""
    
    print("="*70)
    print("TESTING PACKAGE INSTALLATIONS")
    print("="*70)
    print()
    
    packages = [
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("sklearn", "scikit-learn"),
        ("xgboost", "XGBoost"),
        ("lightgbm", "LightGBM"),
        ("optuna", "Optuna"),
        ("matplotlib", "Matplotlib"),
        ("seaborn", "Seaborn"),
        ("plotly", "Plotly"),
        ("shap", "SHAP"),
        ("lime", "LIME"),
        ("streamlit", "Streamlit"),
        ("joblib", "Joblib"),
        ("imblearn", "imbalanced-learn"),
    ]
    
    failed = []
    passed = []
    
    for module_name, display_name in packages:
        try:
            __import__(module_name)
            print(f"✓ {display_name:20s} - OK")
            passed.append(display_name)
        except ImportError as e:
            print(f"✗ {display_name:20s} - FAILED: {str(e)}")
            failed.append(display_name)
    
    print()
    print("="*70)
    print(f"RESULTS: {len(passed)}/{len(packages)} packages installed correctly")
    print("="*70)
    
    if failed:
        print("\n⚠️  Failed packages:")
        for pkg in failed:
            print(f"   - {pkg}")
        print("\nTo install missing packages, run:")
        print("   pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All packages installed successfully!")
        return True


def test_project_structure():
    """Test if project structure is correct"""
    
    print("\n" + "="*70)
    print("TESTING PROJECT STRUCTURE")
    print("="*70)
    print()
    
    required_dirs = [
        "src",
        "app",
        "notebooks",
        "data",
        "models",
    ]
    
    required_files = [
        "requirements.txt",
        "README.md",
        "Dockerfile",
        "train_all_models.py",
        "src/data_loader.py",
        "src/preprocessing.py",
        "src/feature_engineering.py",
        "src/train_models.py",
        "src/evaluation.py",
        "src/explainability.py",
        "app/streamlit_app.py",
    ]
    
    missing_dirs = []
    missing_files = []
    
    # Check directories
    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if dir_path.exists():
            print(f"✓ Directory: {dir_name}")
        else:
            print(f"✗ Directory: {dir_name} - MISSING")
            missing_dirs.append(dir_name)
    
    print()
    
    # Check files
    for file_name in required_files:
        file_path = Path(file_name)
        if file_path.exists():
            print(f"✓ File: {file_name}")
        else:
            print(f"✗ File: {file_name} - MISSING")
            missing_files.append(file_name)
    
    print()
    print("="*70)
    
    if missing_dirs or missing_files:
        print("⚠️  Some files/directories are missing!")
        if missing_dirs:
            print("\nMissing directories:")
            for d in missing_dirs:
                print(f"   - {d}")
        if missing_files:
            print("\nMissing files:")
            for f in missing_files:
                print(f"   - {f}")
        return False
    else:
        print("✅ Project structure is correct!")
        return True


def test_python_version():
    """Test if Python version is compatible"""
    
    print("\n" + "="*70)
    print("TESTING PYTHON VERSION")
    print("="*70)
    print()
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 9:
        print("✅ Python version is compatible (3.9+)")
        return True
    else:
        print("⚠️  Python 3.9 or higher is required!")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False


def test_module_imports():
    """Test if custom modules can be imported"""
    
    print("\n" + "="*70)
    print("TESTING CUSTOM MODULES")
    print("="*70)
    print()
    
    sys.path.append(str(Path(__file__).parent / "src"))
    
    modules = [
        "data_loader",
        "preprocessing",
        "feature_engineering",
        "train_models",
        "evaluation",
        "explainability",
    ]
    
    failed = []
    
    for module_name in modules:
        try:
            __import__(module_name)
            print(f"✓ {module_name}")
        except Exception as e:
            print(f"✗ {module_name} - FAILED: {str(e)}")
            failed.append(module_name)
    
    print()
    print("="*70)
    
    if failed:
        print("⚠️  Some modules failed to import!")
        return False
    else:
        print("✅ All custom modules imported successfully!")
        return True


def main():
    """Run all tests"""
    
    print("\n" + "="*70)
    print("DUAL DISEASE AI PREDICTION SYSTEM - INSTALLATION TEST")
    print("="*70)
    print()
    
    results = []
    
    # Test Python version
    results.append(("Python Version", test_python_version()))
    
    # Test project structure
    results.append(("Project Structure", test_project_structure()))
    
    # Test package imports
    results.append(("Package Imports", test_imports()))
    
    # Test custom modules
    results.append(("Custom Modules", test_module_imports()))
    
    # Summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    print()
    
    all_passed = True
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name:20s}: {status}")
        if not passed:
            all_passed = False
    
    print()
    print("="*70)
    
    if all_passed:
        print("🎉 ALL TESTS PASSED!")
        print()
        print("You can now:")
        print("1. Train models: python train_all_models.py")
        print("2. Run the app: streamlit run app/streamlit_app.py")
        print("   Or on Windows: run_app.bat")
    else:
        print("⚠️  SOME TESTS FAILED!")
        print()
        print("Please fix the issues above before proceeding.")
        print("If packages are missing, run: pip install -r requirements.txt")
    
    print("="*70)
    print()
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
