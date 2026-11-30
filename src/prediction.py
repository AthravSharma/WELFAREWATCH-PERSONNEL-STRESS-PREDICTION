"""Loading saved models, making predictions and explaining them (no Streamlit here)."""
import json
from datetime import datetime

import joblib
import pandas as pd
import sklearn

from src.config import FEATURES, METRICS_PATH, MODEL_DIR, MODEL_FILES, STRESS_LABELS


def models_ready():
    """True only if every model file exists AND was saved with this scikit-learn version.

    If the version differs (e.g. on another computer) we report False so the app retrains.
    """
    if not (METRICS_PATH.exists() and all((MODEL_DIR / f).exists() for f in MODEL_FILES.values())):
        return False
    try:
        return json.loads(METRICS_PATH.read_text()).get("sklearn_version") == sklearn.__version__
    except (ValueError, OSError):
        return False


def load_trained_models():
    return {name: joblib.load(MODEL_DIR / file) for name, file in MODEL_FILES.items()}


def load_metrics():
    return json.loads(METRICS_PATH.read_text())


def predict_stress(pipeline, inputs):
    """Run one employee's inputs through a trained pipeline."""
    row = pd.DataFrame([inputs])[FEATURES]
    label = str(pipeline.predict(row)[0])
    proba = pipeline.predict_proba(row)[0]
    by_class = dict(zip(pipeline.classes_, proba))
    probabilities = {lab: float(by_class.get(lab, 0.0)) for lab in STRESS_LABELS}
    return {"label": label, "confidence": probabilities[label], "probabilities": probabilities}


def validate_inputs(inputs):
    """Return (errors, warnings). Errors block the prediction; warnings do not."""
    errors, warnings = [], []
    if not 18 <= inputs["Age"] <= 70:
        errors.append("Age must be between 18 and 70.")
    if inputs["Working_Hours"] + inputs["Sleep_Hours"] > 24:
        errors.append("Working hours plus sleep hours cannot be more than 24 hours a day.")
    elif inputs["Working_Hours"] + inputs["Sleep_Hours"] > 20:
        warnings.append("Work and sleep together leave less than 4 hours for everything else.")
    if inputs["Working_Hours"] > 12:
        warnings.append("Working more than 12 hours a day is outside the range the models mostly saw.")
    if inputs["Sleep_Hours"] < 4:
        warnings.append("Sleep below 4 hours is outside the range the models mostly saw.")
    return errors, warnings


def explain_inputs(inputs):
    """Simple rule-of-thumb notes on which inputs stand out (not the model's internals)."""
    risks, helps = [], []
    if inputs["Working_Hours"] >= 10: risks.append(f"Long working days ({inputs['Working_Hours']:g} h)")
    elif inputs["Working_Hours"] <= 8: helps.append("Reasonable working hours")
    if inputs["Sleep_Hours"] < 6: risks.append(f"Short sleep ({inputs['Sleep_Hours']:g} h)")
    elif inputs["Sleep_Hours"] >= 7: helps.append("Healthy amount of sleep")
    if inputs["Workload"] >= 7: risks.append("Heavy workload")
    elif inputs["Workload"] <= 4: helps.append("Manageable workload")
    if inputs["Work_Pressure"] >= 7: risks.append("High work pressure")
    elif inputs["Work_Pressure"] <= 4: helps.append("Low work pressure")
    if inputs["Job_Satisfaction"] <= 4: risks.append("Low job satisfaction")
    elif inputs["Job_Satisfaction"] >= 7: helps.append("Good job satisfaction")
    if inputs["Physical_Activity"] == "Low": risks.append("Little physical activity")
    elif inputs["Physical_Activity"] == "High": helps.append("Regular physical activity")
    if inputs["Work_Life_Balance"] == "Poor": risks.append("Poor work-life balance")
    elif inputs["Work_Life_Balance"] == "Good": helps.append("Good work-life balance")
    return risks, helps


RESULT_TEXT = {
    "Low": "The model found this profile similar to employees who were labelled Low stress in the training data.",
    "Medium": "The model found this profile similar to employees labelled Medium stress. Some factors are balanced and some are under strain.",
    "High": "The model found this profile similar to employees labelled High stress, mostly because several strain factors occur together.",
}

SUGGESTIONS = {
    "Low": ["Keep your current sleep and exercise routine.",
            "Take regular short breaks during the working day.",
            "Stay connected with colleagues, friends and family."],
    "Medium": ["Aim for 7 to 8 hours of sleep on most nights.",
               "Plan short walks or stretching breaks during the day.",
               "Talk to your manager if the workload keeps growing.",
               "Set a clear time to switch off from work each evening."],
    "High": ["Talk to a manager, HR or a trusted person about your workload.",
             "Protect your sleep and try to keep a regular bedtime.",
             "Take real breaks and use your leave days.",
             "If you feel overwhelmed for weeks, speak with a doctor or counsellor."],
}


def history_record(inputs, algorithm, result):
    """One row for the prediction history table."""
    return {
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **{k.replace("_", " "): inputs[k] for k in FEATURES},
        "Algorithm": algorithm,
        "Predicted Stress": result["label"],
        "Confidence (%)": round(result["confidence"] * 100, 1),
    }
