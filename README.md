# WelfareWatch: Personnel Stress Prediction

A supervised machine learning project that predicts whether an employee's stress is **Low, Medium or
High** from eight workplace and lifestyle factors, with a modern Streamlit dashboard.

> Educational screening tool, **not a medical diagnosis**. The dataset is **synthetic**.

## Features
- Four supervised classifiers: Decision Tree, Random Forest, Logistic Regression, KNN.
- Full pipeline: missing-value handling, categorical encoding, scaling, 80:20 stratified split, no data leakage.
- Metrics from real test results: accuracy, precision, recall, F1-score and confusion matrices.
- Six-page dashboard: Home, Stress Prediction, Employee Analytics, Dataset Explorer, Model Performance, About.
- Prediction form with validation, loading indicator, colour-coded result, confidence and suggestions.
- Prediction history (session state) with CSV download, dataset filtering, interactive Plotly charts.

## Technology stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Joblib, custom CSS.

## Folder structure
```
WelfareWatch/
  app.py                  Streamlit dashboard (all six pages)
  requirements.txt        Python packages
  README.md               This file
  PROJECT_REPORT.md       University report
  .streamlit/config.toml  Theme colours
  data/stress_dataset.csv Labelled synthetic dataset (+ DATASET_INFO.md)
  models/                 4 trained .joblib pipelines + metrics.json
  src/
    config.py             Paths, feature lists, constants
    data_preprocessing.py Dataset generation, loading, preprocessing pipeline, split
    train_model.py        Trains, evaluates, compares and saves the four models
    evaluation.py         Metrics, best-model choice, Matplotlib/Seaborn figures
    prediction.py         Load models, predict, validate inputs, explain, suggestions
  assets/logo.png         Logo (assets/eda/ holds figures made by training)
  tests/test_project.py   35 automated checks for the ML side
```

## Installation and running (macOS)
Open Terminal and go to the folder where you saved the project (example below uses Downloads).

```bash
# 1. Open the project in VS Code
cd ~/Downloads/WelfareWatch
code .
# if "code" is not found: open VS Code, press Cmd+Shift+P, run
# "Shell Command: Install 'code' command in PATH", or use:  open -a "Visual Studio Code" .

# 2. Create a virtual environment (Python 3.10 or newer; check with: python3 --version)
python3 -m venv venv

# 3. Activate it (your prompt will start with "(venv)")
source venv/bin/activate

# 4. Install the dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 5. (Optional) Train the models again and see the results in the terminal
python -m src.train_model

# 6. (Optional) Run the automated checks
python tests/test_project.py

# 7. Start the app
streamlit run app.py
```
The app opens at http://localhost:8501. If the saved models were made with a different scikit-learn
version, the app retrains them automatically on first start (about 15 seconds).
To stop the app press `Ctrl+C`. To leave the environment type `deactivate`.

In VS Code you can also select the interpreter: Cmd+Shift+P -> "Python: Select Interpreter" -> `venv`.

## Screenshots
Run the app and add your own screenshots here (Cmd+Shift+4 on Mac), for example:

| Page | Screenshot |
|------|------------|
| Home Dashboard | `screenshots/home.png` |
| Stress Prediction | `screenshots/prediction.png` |
| Employee Analytics | `screenshots/analytics.png` |
| Dataset Explorer | `screenshots/explorer.png` |
| Model Performance | `screenshots/performance.png` |
| About | `screenshots/about.png` |

## Results (from `python -m src.train_model`, seed 42, 200 test rows)
| Algorithm | Accuracy | Precision | Recall | F1-score |
|-----------|---------:|----------:|-------:|---------:|
| Decision Tree | 0.715 | 0.744 | 0.715 | 0.723 |
| Random Forest | 0.765 | 0.781 | 0.770 | 0.771 |
| Logistic Regression | 0.760 | 0.774 | 0.764 | 0.766 |
| KNN | 0.775 | 0.777 | 0.779 | 0.777 |

Best on the test set: **KNN**. The differences between the top three are small (a few test rows).
