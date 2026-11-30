"""Shared paths and constants for WelfareWatch.

Keeping them in one file means every other file agrees on names and locations.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "stress_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
METRICS_PATH = MODEL_DIR / "metrics.json"

RANDOM_STATE = 42          # makes every run give the same split and results
TEST_SIZE = 0.20           # 80:20 train-test split

TARGET = "Stress_Level"
STRESS_LABELS = ["Low", "Medium", "High"]          # order used in every chart

NUMERIC_FEATURES = ["Age", "Working_Hours", "Sleep_Hours", "Workload",
                    "Work_Pressure", "Job_Satisfaction"]
CATEGORICAL_FEATURES = ["Physical_Activity", "Work_Life_Balance"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Categories are ordered from "worst" to "best" so the encoded numbers mean something.
CATEGORY_ORDER = {
    "Physical_Activity": ["Low", "Moderate", "High"],
    "Work_Life_Balance": ["Poor", "Average", "Good"],
}

FEATURE_DESCRIPTIONS = {
    "Age": "Employee age in years (21 to 60).",
    "Working_Hours": "Average hours worked per day, including overtime (4 to 14).",
    "Sleep_Hours": "Average hours of sleep per night (4 to 9.5).",
    "Workload": "How heavy the workload feels, from 1 (very light) to 10 (overwhelming).",
    "Work_Pressure": "Pressure from deadlines and targets, from 1 (none) to 10 (extreme).",
    "Job_Satisfaction": "How satisfied the employee is with the job, from 1 (very unhappy) to 10 (very happy).",
    "Physical_Activity": "Weekly exercise habit: Low, Moderate or High.",
    "Work_Life_Balance": "How well work and personal life are balanced: Poor, Average or Good.",
    "Stress_Level": "TARGET label to predict: Low, Medium or High stress.",
}

# Model name -> file name (used for saving and loading)
MODEL_FILES = {
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "KNN": "knn.joblib",
}
MODEL_DESCRIPTIONS = {
    "Decision Tree": "Asks a chain of yes/no questions about the inputs, like a flowchart.",
    "Random Forest": "Many decision trees vote together, which is usually more accurate and stable.",
    "Logistic Regression": "Learns a weight for each input and turns the weighted sum into class probabilities.",
    "KNN": "Finds the 7 most similar employees in the training data and copies their majority label.",
}
