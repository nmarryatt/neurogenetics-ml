from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import PredefinedSplit, cross_validate

from src.eeg_modelling_models import (
    feature_subtype_columns,
    make_first_attempt_models,
    prepare_xy,
)


def random_forest_feature_importances(
    datasets: dict[str, pd.DataFrame],
    feature_columns: dict[str, list[str]],
    view_specs: list[dict[str, str]],
    random_state: int = 7,
    target_col: str = "APOE_group",
    positive_label: str = "e4_carrier",
) -> pd.DataFrame:
    """Fit selected Random Forest view models and return training-set feature importances."""
    model = make_first_attempt_models(random_state=random_state)["random_forest"]
    rows = []

    for view in view_specs:
        dataset_name = view["dataset"]
        feature_subtype = view["feature_subtype"]
        view_label = view["view_label"]
        cols = feature_subtype_columns(feature_columns[dataset_name])[feature_subtype]
        train_df = datasets[dataset_name].loc[datasets[dataset_name]["split"] == "train"].copy()
        _, X_train, y_train, x_cols = prepare_xy(train_df, cols, target_col, positive_label)
        fitted = clone(model).fit(X_train, y_train)
        importances = fitted.named_steps["model"].feature_importances_

        rows.extend(
            {
                "view": view_label,
                "dataset": dataset_name,
                "feature_subtype": feature_subtype,
                "feature": feature,
                "importance": importance,
            }
            for feature, importance in zip(x_cols, importances, strict=True)
        )

    out = pd.DataFrame(rows)
    out["rank_within_view"] = out.groupby("view")["importance"].rank(method="first", ascending=False).astype(int)
    return out.sort_values(["view", "rank_within_view"])



def evaluate_three_view_probability_ensemble(
    datasets: dict[str, pd.DataFrame],
    feature_columns: dict[str, list[str]],
    view_specs: list[dict[str, str]],
    random_state: int = 7,
    target_col: str = "APOE_group",
    positive_label: str = "e4_carrier",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average Random Forest predicted probabilities from selected EEG feature views."""
    model = make_first_attempt_models(random_state=random_state)["random_forest"]
    reference_df = datasets[view_specs[0]["dataset"]]
    train_subjects = reference_df.loc[reference_df["split"] == "train", ["subject_id", target_col, "cv_fold"]]
    test_subjects = reference_df.loc[reference_df["split"] == "test", ["subject_id", target_col]]
    train_subjects = train_subjects.loc[train_subjects[target_col].notna()].copy()
    test_subjects = test_subjects.loc[test_subjects[target_col].notna()].copy()

    y_train_all = (train_subjects[target_col] == positive_label).astype(int).to_numpy()
    cv_fold = train_subjects["cv_fold"].astype(int).to_numpy()

    cv_predictions = []
    for fold in sorted(np.unique(cv_fold)):
        val_subject_ids = train_subjects.loc[cv_fold == fold, "subject_id"]
        fold_train_subject_ids = train_subjects.loc[cv_fold != fold, "subject_id"]
        fold_probs = []

        for view in view_specs:
            dataset_name = view["dataset"]
            feature_subtype = view["feature_subtype"]
            cols = feature_subtype_columns(feature_columns[dataset_name])[feature_subtype]
            view_df = datasets[dataset_name]
            fold_train_df = view_df.loc[view_df["subject_id"].isin(fold_train_subject_ids)].copy()
            fold_val_df = view_df.loc[view_df["subject_id"].isin(val_subject_ids)].copy()
            _, X_fold_train, y_fold_train, x_cols = prepare_xy(fold_train_df, cols, target_col, positive_label)
            val_prepared, X_fold_val, y_fold_val, _ = prepare_xy(fold_val_df, cols, target_col, positive_label)
            X_fold_val = X_fold_val.reindex(columns=x_cols)
            fitted = clone(model).fit(X_fold_train, y_fold_train)
            fold_probs.append(fitted.predict_proba(X_fold_val)[:, list(fitted.classes_).index(1)])

        mean_prob = np.mean(fold_probs, axis=0)
        cv_predictions.append(
            pd.DataFrame(
                {
                    "subject_id": val_prepared["subject_id"].to_numpy(),
                    "evaluation": "CV",
                    "fold": fold,
                    "true_label": y_fold_val.to_numpy(),
                    "predicted_probability": mean_prob,
                    "predicted_label": (mean_prob >= 0.5).astype(int),
                }
            )
        )

    cv_predictions_df = pd.concat(cv_predictions, ignore_index=True)
    cv_bal_acc = balanced_accuracy_score(cv_predictions_df["true_label"], cv_predictions_df["predicted_label"])

    test_probs = []
    for view in view_specs:
        dataset_name = view["dataset"]
        feature_subtype = view["feature_subtype"]
        cols = feature_subtype_columns(feature_columns[dataset_name])[feature_subtype]
        view_df = datasets[dataset_name]
        train_df = view_df.loc[view_df["subject_id"].isin(train_subjects["subject_id"])].copy()
        test_df = view_df.loc[view_df["subject_id"].isin(test_subjects["subject_id"])].copy()
        _, X_train, y_train, x_cols = prepare_xy(train_df, cols, target_col, positive_label)
        test_prepared, X_test, y_test, _ = prepare_xy(test_df, cols, target_col, positive_label)
        X_test = X_test.reindex(columns=x_cols)
        fitted = clone(model).fit(X_train, y_train)
        test_probs.append(fitted.predict_proba(X_test)[:, list(fitted.classes_).index(1)])

    test_mean_prob = np.mean(test_probs, axis=0)
    test_predictions_df = pd.DataFrame(
        {
            "subject_id": test_prepared["subject_id"].to_numpy(),
            "evaluation": "Test fold",
            "fold": np.nan,
            "true_label": y_test.to_numpy(),
            "predicted_probability": test_mean_prob,
            "predicted_label": (test_mean_prob >= 0.5).astype(int),
        }
    )
    predictions = pd.concat([cv_predictions_df, test_predictions_df], ignore_index=True)
    test_bal_acc = balanced_accuracy_score(test_predictions_df["true_label"], test_predictions_df["predicted_label"])

    summary = pd.DataFrame(
        [
            {
                "model": "three_view_random_forest_probability_ensemble",
                "views": " + ".join(view["view_label"] for view in view_specs),
                "n_subjects_train": train_subjects["subject_id"].nunique(),
                "n_subjects_test": test_subjects["subject_id"].nunique(),
                "cv_balanced_accuracy": cv_bal_acc,
                "test_balanced_accuracy": test_bal_acc,
            }
        ]
    )
    return summary, predictions


def evaluate_random_forest_feature_combo(
    datasets: dict[str, pd.DataFrame],
    feature_columns: dict[str, list[str]],
    dataset_name: str,
    feature_subtypes: tuple[str, ...],
    combo_label: str,
    random_state: int = 7,
    target_col: str = "APOE_group",
    positive_label: str = "e4_carrier",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit one Random Forest using a selected combination of feature families."""
    model = make_first_attempt_models(random_state=random_state)["random_forest"]
    subtype_cols = feature_subtype_columns(feature_columns[dataset_name])
    combo_cols = [col for subtype in feature_subtypes for col in subtype_cols[subtype]]

    df = datasets[dataset_name]
    train_df = df.loc[df["split"] == "train"].copy()
    test_df = df.loc[df["split"] == "test"].copy()
    train_df, X_train, y_train, x_cols = prepare_xy(train_df, combo_cols, target_col, positive_label)
    test_df, X_test, y_test, _ = prepare_xy(test_df, combo_cols, target_col, positive_label)
    X_test = X_test.reindex(columns=x_cols)
    cv = PredefinedSplit(test_fold=train_df["cv_fold"].astype(int).to_numpy() - 1)

    cv_scores = cross_validate(
        clone(model),
        X_train,
        y_train,
        cv=cv,
        scoring=["balanced_accuracy"],
        n_jobs=1,
        error_score="raise",
    )
    fitted = clone(model).fit(X_train, y_train)
    y_pred = fitted.predict(X_test)

    summary = pd.DataFrame(
        [
            {
                "dataset": dataset_name,
                "feature_set": combo_label,
                "model": "random_forest",
                "n_subjects_train": train_df["subject_id"].nunique(),
                "n_subjects_test": test_df["subject_id"].nunique(),
                "n_features_input": X_train.shape[1],
                "cv_balanced_accuracy_mean": cv_scores["test_balanced_accuracy"].mean(),
                "cv_balanced_accuracy_sd": cv_scores["test_balanced_accuracy"].std(),
                "test_balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
            }
        ]
    )

    importances = pd.DataFrame(
        {
            "feature_set": combo_label,
            "feature": x_cols,
            "importance": fitted.named_steps["model"].feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importances["rank"] = range(1, len(importances) + 1)
    return summary, importances


def evaluate_random_forest_feature_combo_with_metrics(
    datasets: dict[str, pd.DataFrame],
    feature_columns: dict[str, list[str]],
    dataset_name: str,
    feature_subtypes: tuple[str, ...],
    combo_label: str,
    random_state: int = 7,
    target_col: str = "APOE_group",
    positive_label: str = "e4_carrier",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit one selected Random Forest feature combo and return held-out test metrics."""
    model = make_first_attempt_models(random_state=random_state)["random_forest"]
    subtype_cols = feature_subtype_columns(feature_columns[dataset_name])
    combo_cols = [col for subtype in feature_subtypes for col in subtype_cols[subtype]]

    df = datasets[dataset_name]
    train_df = df.loc[df["split"] == "train"].copy()
    test_df = df.loc[df["split"] == "test"].copy()
    train_df, X_train, y_train, x_cols = prepare_xy(train_df, combo_cols, target_col, positive_label)
    test_df, X_test, y_test, _ = prepare_xy(test_df, combo_cols, target_col, positive_label)
    X_test = X_test.reindex(columns=x_cols)

    fitted = clone(model).fit(X_train, y_train)
    y_pred = fitted.predict(X_test)
    y_prob = fitted.predict_proba(X_test)[:, list(fitted.classes_).index(1)]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    metrics = pd.DataFrame(
        [
            {
                "dataset": dataset_name,
                "feature_set": combo_label,
                "model": "random_forest",
                "n_subjects_train": train_df["subject_id"].nunique(),
                "n_subjects_test": test_df["subject_id"].nunique(),
                "n_features_input": len(x_cols),
                "accuracy": accuracy_score(y_test, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                "sensitivity_recall": recall_score(y_test, y_pred, zero_division=0),
                "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
                "roc_auc": roc_auc_score(y_test, y_prob) if y_test.nunique() == 2 else np.nan,
                "true_negatives": tn,
                "false_positives": fp,
                "false_negatives": fn,
                "true_positives": tp,
            }
        ]
    )

    predictions = test_df[["subject_id", target_col]].copy()
    predictions["true_label"] = y_test.to_numpy()
    predictions["predicted_label"] = y_pred
    predictions["predicted_probability"] = y_prob
    return metrics, predictions
