from __future__ import annotations

import pandas as pd

from src.eeg_modelling_constants import BASE_METADATA_COLS, ID_COLS


def validate_subject_feature_table(features_long: pd.DataFrame) -> None:
    """Check long-table keys and any subject metadata present, before joins/pivot.

    The same check can run before metadata are attached. Missing genotype values
    remain missing; a modelling target must be checked separately before fitting.
    """
    required = {"subject_id", "condition"}
    if not required.issubset(features_long):
        raise ValueError("Feature table requires subject_id and condition columns.")
    if features_long.empty or features_long[["subject_id", "condition"]].isna().any().any():
        raise ValueError("Feature keys must be nonmissing and the table nonempty.")
    if features_long.duplicated(["subject_id", "condition"]).any():
        raise ValueError("Duplicate subject-condition keys; resolve upstream rather than dropping rows.")
    if not features_long.condition.isin(["eyes_open", "eyes_closed"]).all():
        raise ValueError("Unexpected recording condition.")
    metadata = [c for c in BASE_METADATA_COLS if c != "subject_id" and c in features_long]
    if features_long.groupby("subject_id")[metadata].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting subject metadata (labels, split, fold or covariates) across conditions.")
    for column, allowed in (("APOE_group", ["non_e4", "e4_carrier"]),
                            ("PICALM_group", ["AA_AG", "GG"]),
                            ("split", ["train", "test"])):
        if column in features_long and not features_long[column].dropna().isin(allowed).all():
            raise ValueError(f"Unexpected {column} values.")
    if "split" in features_long and features_long["split"].isna().any():
        raise ValueError("Missing subject split assignments.")
    if {"split", "cv_fold"}.issubset(features_long):
        folds = features_long.loc[features_long["split"] == "train", "cv_fold"]
        try:
            folds = pd.to_numeric(folds, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("Training CV folds must be numeric.") from exc
        if folds.isna().any():
            raise ValueError("Training CV folds must be nonmissing positive integers.")
        if not ((folds >= 1) & (folds % 1 == 0)).all():
            raise ValueError("Training CV folds must be positive integers.")


def make_subject_level_datasets(
    features_long: pd.DataFrame,
    *,
    include_precomputed_microstates: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    """Create subject-level tables, excluding precomputed microstates by default.

    Cohort-level templates learned before CV include validation participants.
    Such features must not enter primary CV comparisons, including the combined
    condition table. Opt in only for explicitly exploratory analyses; this flag
    does not make precomputed microstates safe for cross-validation.
    """
    validate_subject_feature_table(features_long)
    if not set(BASE_METADATA_COLS).issubset(features_long):
        raise ValueError("Missing required subject metadata columns.")
    feature_cols = [
        col
        for col in features_long.columns
        if col not in ID_COLS and pd.api.types.is_numeric_dtype(features_long[col])
        and (include_precomputed_microstates or not col.startswith("microstate_"))
    ]
    subject_metadata = features_long[BASE_METADATA_COLS].drop_duplicates("subject_id")

    def condition_dataset(condition: str) -> pd.DataFrame:
        cols = BASE_METADATA_COLS + feature_cols
        out = features_long.loc[features_long["condition"] == condition, cols].copy()
        return out.reset_index(drop=True)

    wide = features_long.pivot(index="subject_id", columns="condition", values=feature_cols)
    wide.columns = [f"{feature}_{condition}" for feature, condition in wide.columns]
    combined = subject_metadata.merge(wide.reset_index(), on="subject_id", how="inner", validate="one_to_one")

    datasets = {
        "eyes_closed": condition_dataset("eyes_closed"),
        "eyes_open": condition_dataset("eyes_open"),
        "combined": combined,
    }
    feature_columns = {
        name: [col for col in df.columns if col not in ID_COLS and pd.api.types.is_numeric_dtype(df[col])]
        for name, df in datasets.items()
    }
    return datasets, feature_columns


def dataset_summary(datasets: dict[str, pd.DataFrame], feature_columns: dict[str, list[str]]) -> pd.DataFrame:
    """Summarize sample size and feature count for each modelling dataset."""
    return pd.DataFrame(
        [
            {
                "dataset": name,
                "n_subjects": df["subject_id"].nunique(),
                "n_train_subjects": df.loc[df["split"] == "train", "subject_id"].nunique(),
                "n_test_subjects": df.loc[df["split"] == "test", "subject_id"].nunique(),
                "n_features": len(feature_columns[name]),
            }
            for name, df in datasets.items()
        ]
    )


