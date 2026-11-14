from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_cv_test_balanced_accuracy(
    results: pd.DataFrame,
    output_path: str | Path,
    title: str,
    group_col: str = "dataset",
    height: float = 4.8,
) -> plt.Figure:
    """Plot CV and held-out test balanced accuracy side by side."""
    plot_df = results.melt(
        id_vars=[group_col, "model"],
        value_vars=["cv_balanced_accuracy_mean", "test_balanced_accuracy"],
        var_name="evaluation",
        value_name="balanced_accuracy",
    )
    plot_df["evaluation"] = plot_df["evaluation"].map(
        {
            "cv_balanced_accuracy_mean": "CV",
            "test_balanced_accuracy": "Test fold",
        }
    )
    plot_df["analysis"] = plot_df[group_col] + " | " + plot_df["model"]
    order = (
        results.assign(analysis=results[group_col] + " | " + results["model"])
        .sort_values("cv_balanced_accuracy_mean", ascending=False)["analysis"]
    )

    fig, ax = plt.subplots(figsize=(10, height))
    sns.barplot(
        data=plot_df,
        y="analysis",
        x="balanced_accuracy",
        hue="evaluation",
        order=order,
        ax=ax,
    )
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xlabel("Balanced accuracy")
    ax.set_ylabel("")
    ax.set_title(title)
    ax.legend(title="", frameon=False)
    sns.despine()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_feature_subtype_results(
    results: pd.DataFrame,
    dataset: str,
    output_path: str | Path,
    title: str,
) -> plt.Figure:
    """Plot CV and held-out test balanced accuracy by model for one condition."""
    dataset_results = results.loc[results["dataset"] == dataset].copy()
    plot_df = dataset_results.melt(
        id_vars=["feature_subtype", "model"],
        value_vars=["cv_balanced_accuracy_mean", "test_balanced_accuracy"],
        var_name="evaluation",
        value_name="balanced_accuracy",
    )
    plot_df["evaluation"] = plot_df["evaluation"].map(
        {
            "cv_balanced_accuracy_mean": "CV",
            "test_balanced_accuracy": "Test fold",
        }
    )
    subtype_labels = {
        "spectral": "Spectral",
        "aperiodic_periodic": "Aperiodic/periodic",
        "time_complexity": "Time/complexity",
        "connectivity_graph": "Connectivity/graph",
        "microstate": "Microstate",
    }
    model_labels = {
        "logistic_regression_l2_c0.1": "Logistic regression",
        "random_forest": "Random forest",
        "xgboost_gradient_boosting": "XGBoost",
    }
    plot_df["feature_family"] = plot_df["feature_subtype"].map(subtype_labels)
    plot_df["model_label"] = plot_df["model"].map(model_labels)
    subtype_order = [
        "Spectral",
        "Aperiodic/periodic",
        "Time/complexity",
        "Connectivity/graph",
        "Microstate",
    ]
    model_order = [
        "Logistic regression",
        "Random forest",
        "XGBoost",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharex=True, sharey=True)
    for ax, evaluation in zip(axes, ["CV", "Test fold"], strict=True):
        sns.barplot(
            data=plot_df.loc[plot_df["evaluation"] == evaluation],
            y="feature_family",
            x="balanced_accuracy",
            hue="model_label",
            order=[name for name in subtype_order if name in plot_df["feature_family"].unique()],
            hue_order=[name for name in model_order if name in plot_df["model_label"].unique()],
            ax=ax,
        )
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.6)
        ax.set_title(evaluation)
        ax.set_xlabel("Balanced accuracy")
        ax.set_ylabel("")
        ax.legend_.remove()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(title, y=0.98)
    sns.despine()
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig



def plot_top_feature_importances(
    importances: pd.DataFrame,
    output_path: str | Path,
    top_n: int = 15,
) -> plt.Figure:
    """Plot the top Random Forest feature importances within each selected view."""
    top = importances.loc[importances["rank_within_view"] <= top_n].copy()
    views = top["view"].drop_duplicates().tolist()
    fig, axes = plt.subplots(len(views), 1, figsize=(10, 3.4 * len(views)), squeeze=False)

    for ax, view in zip(axes.ravel(), views, strict=True):
        view_df = top.loc[top["view"] == view].sort_values("importance", ascending=True)
        sns.barplot(data=view_df, y="feature", x="importance", color="#377eb8", ax=ax)
        ax.set_title(view)
        ax.set_xlabel("Random Forest feature importance")
        ax.set_ylabel("")

    sns.despine()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


