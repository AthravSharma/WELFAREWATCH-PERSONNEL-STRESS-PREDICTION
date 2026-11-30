"""Plain-Python tests for the machine learning side.  Run:  python tests/test_project.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import FEATURES, MODEL_FILES, STRESS_LABELS, TARGET
from src.data_preprocessing import build_preprocessor, generate_synthetic_dataset, load_dataset, split_data
from src.evaluation import evaluate_model
from src.prediction import (explain_inputs, load_metrics, load_trained_models, models_ready,
                            predict_stress, validate_inputs)

passed = 0


def check(condition, message):
    global passed
    assert condition, "FAILED: " + message
    passed += 1
    print("PASS:", message)


df = load_dataset()
check(len(df) >= 500, f"dataset has at least 500 records ({len(df)})")
check(set(FEATURES + [TARGET]) == set(df.columns), "dataset has the 8 features and the target")
check(set(df[TARGET].unique()) == set(STRESS_LABELS), "target has Low, Medium and High")
check(df[TARGET].isna().sum() == 0, "no missing target labels")
check(df[FEATURES].isna().sum().sum() > 0, "dataset has missing feature values (to demonstrate imputation)")
check(generate_synthetic_dataset().equals(generate_synthetic_dataset()), "dataset generation is reproducible")

X_train, X_test, y_train, y_test = split_data(df)
check(len(X_train) == 800 and len(X_test) == 200, "80:20 split gives 800 train / 200 test")
check(abs((y_train == "High").mean() - (y_test == "High").mean()) < 0.02, "split keeps class proportions (stratified)")

# Leakage check: preprocessing statistics must come from TRAINING rows only
pre = build_preprocessor().fit(X_train, y_train)
scaler_mean = pre.named_transformers_["numeric"].named_steps["scale"].mean_
check(not np.allclose(scaler_mean, df[["Age", "Working_Hours", "Sleep_Hours", "Workload", "Work_Pressure",
                                       "Job_Satisfaction"]].fillna(df.median(numeric_only=True)).mean().values),
      "scaler statistics differ from full-dataset statistics (fitted on training data only)")

check(models_ready(), "all four model files and metrics.json exist")
models, metrics = load_trained_models(), load_metrics()
check(list(models) == list(MODEL_FILES) and len(models) == 4, "exactly four models saved and loadable")

for name, model in models.items():
    fresh = evaluate_model(model, X_test, y_test)
    saved = metrics["models"][name]
    check(abs(fresh["accuracy"] - saved["accuracy"]) < 1e-9 and fresh["confusion_matrix"] == saved["confusion_matrix"],
          f"{name}: saved metrics match a fresh evaluation of the loaded model (not hardcoded)")
    check(all(0 <= saved[k] <= 1 for k in ("accuracy", "precision", "recall", "f1_score")), f"{name}: metrics are between 0 and 1")
    check(np.array(saved["confusion_matrix"]).sum() == len(X_test), f"{name}: confusion matrix covers every test row")

best = max(metrics["models"], key=lambda n: (metrics["models"][n]["accuracy"], metrics["models"][n]["f1_score"]))
check(best == metrics["best_model"], f"best model ({best}) matches the actual test results")

calm = dict(Age=30, Working_Hours=6.5, Sleep_Hours=8, Workload=2, Work_Pressure=2, Job_Satisfaction=9,
            Physical_Activity="High", Work_Life_Balance="Good")
strained = dict(Age=30, Working_Hours=12, Sleep_Hours=5, Workload=9, Work_Pressure=9, Job_Satisfaction=2,
                Physical_Activity="Low", Work_Life_Balance="Poor")
for name, model in models.items():
    low, high = predict_stress(model, calm), predict_stress(model, strained)
    check(low["label"] == "Low" and high["label"] == "High", f"{name}: calm profile -> Low, strained profile -> High")
    check(abs(sum(high["probabilities"].values()) - 1) < 1e-6, f"{name}: probabilities add up to 1")

errors, _ = validate_inputs({**calm, "Working_Hours": 14, "Sleep_Hours": 11})
check(len(errors) == 1, "validation blocks more than 24 hours of work plus sleep")
check(validate_inputs(calm) == ([], []), "validation accepts a normal profile")
risks, helps = explain_inputs(strained)
check(len(risks) >= 5 and not helps, "explanation lists the strain factors for the strained profile")

print(f"\nAll {passed} checks passed.")
