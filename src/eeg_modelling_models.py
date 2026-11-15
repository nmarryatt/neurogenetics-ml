from __future__ import annotations

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import PredefinedSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.eeg_modelling_constants import ID_COLS


def make_first_attempt_models(random_state: int = 7) -> dict[str, Pipeline]:
    """Return first-pass models for full-feature APOE carrier prediction."""
    return {
        "logistic_regression_l2_c0.1": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        penalty="l2",
                        C=0.1,
                        max_iter=5000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        max_depth=4,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost_gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=150,
                        max_depth=2,
                        learning_rate=0.05,
                        subsample=0.80,
                        colsample_bytree=0.80,
                        reg_lambda=3.0,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def prepare_xy(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_col: str = "APOE_group",
    positive_label: str = "e4_carrier",
    negative_label: str = "non_e4",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]:
    """Encode declared binary labels; omit missing targets, reject unknown labels.

    For targets other than APOE, pass both positive_label and negative_label.
    """
    if positive_label == negative_label:
        raise ValueError("Positive and negative labels must differ.")
    if not df[target_col].dropna().isin([positive_label, negative_label]).all():
        raise ValueError(f"Unexpected {target_col} label; declare the binary vocabulary explicitly.")
    if not feature_columns or len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Provide nonempty, unique feature columns.")
    if any(col in ID_COLS or col == target_col for col in feature_columns):
        raise ValueError("Metadata and target columns cannot be predictors.")
    if any(col not in df or not pd.api.types.is_numeric_dtype(df[col]) for col in feature_columns):
        raise ValueError("Requested predictors must exist and be numeric.")
    modelling_df = df.loc[df[target_col].notna()].copy()
    if modelling_df.empty:
        raise ValueError("No participants have known target labels.")
    y = (modelling_df[target_col] == positive_label).astype(int)
    x_cols = [
        col
        for col in feature_columns
        if col in modelling_df.columns and pd.api.types.is_numeric_dtype(modelling_df[col])
    ]
    X = modelling_df[x_cols]
    all_missing_cols = X.columns[X.isna().all()].tolist()
    if all_missing_cols:
        X = X.drop(columns=all_missing_cols)
        x_cols = [col for col in x_cols if col not in all_missing_cols]
    return modelling_df, X, y, x_cols


def evaluate_cv_and_test(
    datasets: dict[str, pd.DataFrame],
    feature_columns: dict[str, list[str]],
    models: dict[str, Pipeline],
    target_col: str = "APOE_group",
    positive_label: str = "e4_carrier",
) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, object]]]:
    """Evaluate each dataset/model with CV balanced accuracy and test balanced accuracy."""
    rows = []
    fitted_candidates: dict[tuple[str, str], dict[str, object]] = {}

    for dataset_name, df in datasets.items():
        train_df = df.loc[df["split"] == "train"].copy()
        test_df = df.loc[df["split"] == "test"].copy()

        train_df, X_train, y_train, x_cols = prepare_xy(
            train_df, feature_columns[dataset_name], target_col, positive_label
        )
        test_df, X_test, y_test, _ = prepare_xy(test_df, feature_columns[dataset_name], target_col, positive_label)
        X_test = X_test.reindex(columns=x_cols)
        cv = PredefinedSplit(test_fold=train_df["cv_fold"].astype(int).to_numpy() - 1)

        for model_name, model in models.items():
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

            rows.append(
                {
                    "dataset": dataset_name,
                    "model": model_name,
                    "n_subjects_train": train_df["subject_id"].nunique(),
                    "n_subjects_test": test_df["subject_id"].nunique(),
                    "n_features_input": X_train.shape[1],
                    "cv_balanced_accuracy_mean": cv_scores["test_balanced_accuracy"].mean(),
                    "cv_balanced_accuracy_sd": cv_scores["test_balanced_accuracy"].std(),
                    "test_balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                }
            )

            fitted_candidates[(dataset_name, model_name)] = {
                "model": fitted,
                "x_cols": x_cols,
                "y_test": y_test,
                "y_pred": y_pred,
            }

    results = pd.DataFrame(rows).sort_values("cv_balanced_accuracy_mean", ascending=False)
    return results, fitted_candidates


def feature_subtype_columns(feature_columns: list[str]) -> dict[str, list[str]]:
    """Group EEG features into interpretable feature families."""
    subtype_prefixes = {
        "spectral": ("power_", "theta_beta_ratio_"),
        "aperiodic_periodic": ("aperiodic_", "peak_", "strongest_peak_", "n_oscillatory_peaks_"),
        "time_complexity": ("td_", "hjorth_", "complexity_"),
        "connectivity_graph": ("connectivity_", "graph_"),
        "microstate": ("microstate_",),
    }
    return {
        subtype: [col for col in feature_columns if col.startswith(prefixes)]
        for subtype, prefixes in subtype_prefixes.items()
    }


def evaluate_feature_subtypes(
    datasets: dict[str, pd.DataFrame],
    feature_columns: dict[str, list[str]],
    models: dict[str, Pipeline],
    datasets_to_include: tuple[str, ...] = ("eyes_open", "eyes_closed"),
    target_col: str = "APOE_group",
    positive_label: str = "e4_carrier",
) -> pd.DataFrame:
    """Evaluate each feature family separately in each requested resting condition."""
    rows = []
    for dataset_name in datasets_to_include:
        df = datasets[dataset_name]
        subtype_cols = feature_subtype_columns(feature_columns[dataset_name])
        train_df = df.loc[df["split"] == "train"].copy()
        test_df = df.loc[df["split"] == "test"].copy()

        for subtype, cols in subtype_cols.items():
            if not cols:
                continue

            train_df_prepared, X_train, y_train, x_cols = prepare_xy(train_df, cols, target_col, positive_label)
            test_df_prepared, X_test, y_test, _ = prepare_xy(test_df, cols, target_col, positive_label)
            X_test = X_test.reindex(columns=x_cols)
            cv = PredefinedSplit(test_fold=train_df_prepared["cv_fold"].astype(int).to_numpy() - 1)

            for model_name, model in models.items():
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
                rows.append(
                    {
                        "dataset": dataset_name,
                        "feature_subtype": subtype,
                        "model": model_name,
                        "n_subjects_train": train_df_prepared["subject_id"].nunique(),
                        "n_subjects_test": test_df_prepared["subject_id"].nunique(),
                        "n_features_input": X_train.shape[1],
                        "cv_balanced_accuracy_mean": cv_scores["test_balanced_accuracy"].mean(),
                        "cv_balanced_accuracy_sd": cv_scores["test_balanced_accuracy"].std(),
                        "test_balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                    }
                )

    return pd.DataFrame(rows).sort_values(["dataset", "feature_subtype", "cv_balanced_accuracy_mean"])


