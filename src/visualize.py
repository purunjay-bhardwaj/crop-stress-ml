"""
visualize.py
------------
Generates all matplotlib figures for the project: confusion matrix,
feature importances, actual-vs-predicted efficacy, and MAE comparison.
"""

import sys
sys.path.insert(0, "/home/claude/crop-stress-ml/src")

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = "/home/claude/crop-stress-ml/figures"


def plot_confusion_matrix():
    with open("/home/claude/crop-stress-ml/models/classification_results.json") as f:
        res = json.load(f)
    cm = np.array(res["confusion_matrix"])
    labels = res["confusion_matrix_labels"]

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {res['best_model']} "
                 f"(Accuracy: {res['best_accuracy']:.1%})")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/confusion_matrix.png", dpi=150)
    plt.close()


def plot_feature_importance():
    with open("/home/claude/crop-stress-ml/models/classification_results.json") as f:
        res = json.load(f)
    feats = res["top_features"]
    names = list(feats.keys())[::-1]
    vals = list(feats.values())[::-1]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(names, vals, color="#3a7d44")
    ax.set_xlabel("Feature Importance")
    ax.set_title("Top Predictors of Crop Stress Response (Random Forest)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/feature_importance.png", dpi=150)
    plt.close()


def plot_actual_vs_predicted():
    with open("/home/claude/crop-stress-ml/models/regression_results.json") as f:
        res = json.load(f)
    y_test = np.array(res["y_test"])
    preds = np.array(res["tuned_preds"])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, preds, alpha=0.35, s=12, color="#2b6cb0")
    lims = [0, 100]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Biostimulant Efficacy Score")
    ax.set_ylabel("Predicted Biostimulant Efficacy Score")
    ax.set_title(f"Actual vs. Predicted Efficacy (Tuned XGBoost, R²={res['tuned_xgb']['r2']:.3f})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/actual_vs_predicted.png", dpi=150)
    plt.close()


def plot_mae_comparison():
    with open("/home/claude/crop-stress-ml/models/regression_results.json") as f:
        res = json.load(f)
    labels = ["Baseline\n(untuned)", "Random Forest\n(tuned)", "XGBoost\n(tuned, CV)"]
    maes = [res["baseline_xgb_default"]["mae"], res["tuned_rf"]["mae"], res["tuned_xgb"]["mae"]]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, maes, color=["#a0aec0", "#68a3c9", "#2b6cb0"])
    ax.set_ylabel("Mean Absolute Error")
    ax.set_title(f"MAE by Model — {res['mae_reduction_pct']:.1f}% reduction, tuned vs. baseline")
    for bar, mae in zip(bars, maes):
        ax.text(bar.get_x() + bar.get_width() / 2, mae + 0.05, f"{mae:.2f}", ha="center")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/mae_comparison.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    plot_confusion_matrix()
    plot_feature_importance()
    plot_actual_vs_predicted()
    plot_mae_comparison()
    print("Saved 4 figures to", FIG_DIR)
