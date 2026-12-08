"""Reusable plotting utilities for NewsBot 2.0 analytics."""
import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion(cm, labels, title: str = "Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    return fig
