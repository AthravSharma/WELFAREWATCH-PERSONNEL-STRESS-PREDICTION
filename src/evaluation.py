"""Model evaluation and the Matplotlib/Seaborn figures saved to disk."""
import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from src.config import NUMERIC_FEATURES, STRESS_LABELS, TARGET


def evaluate_model(pipeline, X_test, y_test, labels=STRESS_LABELS):
    """Score a fitted pipeline on the unseen test set (macro = every class counts equally)."""
    y_pred = pipeline.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
    }


def select_best_model(results):
    """Best = highest test accuracy; F1-score breaks ties."""
    return max(results, key=lambda name: (results[name]["accuracy"], results[name]["f1_score"]))


def save_confusion_matrix_png(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="GnBu", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def save_comparison_png(results, path):
    table = pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1_score"]].astype(float)
    ax = table.plot(kind="bar", figsize=(8, 4.2), colormap="winter", rot=0)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.set_title("Model comparison (test set)")
    ax.figure.tight_layout(); ax.figure.savefig(path, dpi=150); plt.close(ax.figure)


def save_eda_plots(df, out_dir):
    """A few exploratory plots for the report (the app has interactive versions)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    palette = {"Low": "#2E9E6B", "Medium": "#F29F05", "High": "#D64545"}

    fig, ax = plt.subplots(figsize=(5, 3.6))
    sns.countplot(data=df, x=TARGET, order=STRESS_LABELS, hue=TARGET, palette=palette,
                  legend=False, ax=ax)
    ax.set_title("Stress level distribution"); fig.tight_layout()
    fig.savefig(out_dir / "stress_distribution.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(df[NUMERIC_FEATURES].corr(), annot=True, fmt=".2f", cmap="GnBu", ax=ax)
    ax.set_title("Correlation of numeric features"); fig.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=150); plt.close(fig)
